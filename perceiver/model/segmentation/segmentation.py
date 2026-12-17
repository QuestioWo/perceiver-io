import os

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch.nn as nn
import torch
from torchmetrics.segmentation import DiceScore
import torch.utils.checkpoint

from einops import rearrange

from perceiver.model.core import (
	EncoderConfig,
	InputAdapter,
	PerceiverConfig,
	PerceiverDecoder,
	PerceiverEncoder,
	PerceiverIO,
)
from perceiver.model.core.lightning import LitModel
from perceiver.model.core.config import DecoderConfig, EncoderConfig, PerceiverConfig
from perceiver.model.image.common import FourierPositionEncoding
from perceiver.data.segmentation.miccai import CT_ONLY, IMAGE_SIZE, NUM_CLASSES
from perceiver.model.core.modules import OutputAdapter

@dataclass
class SegmentationDecoderConfig(DecoderConfig):
	num_output_query_channels: Optional[int] = None
	num_classes: int = NUM_CLASSES
	# "input": output queries are built from the (adapted) input pixels of the slab plus a learned per-slice
	# embedding, as Perceiver IO does for optical flow. "learned": the 2023 dissertation behaviour, one free
	# parameter vector per output voxel (262144 x C for a 256x256x4 slab), i.e. a fixed, input-independent atlas.
	query_mode: str = "input"
	slabs_size: int = 1


@dataclass
class SegmentationEncoderConfig(EncoderConfig):
	num_frequency_bands: int = NUM_CLASSES

class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i  # * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(), target.size())
        loss = 0.0
        for i in range(self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            loss += dice * weight[i]
        return loss / (self.n_classes)

class LitMapper(LitModel):
	def __init__(self, *args: Any, **kwargs: Any):
		super().__init__(*args, **kwargs)
		self.ce_loss = nn.modules.loss.CrossEntropyLoss()
		self.dice_loss = DiceLoss(NUM_CLASSES)
		# Macro Dice over the organ classes (background excluded), on hard predictions.
		self.dice = DiceScore(num_classes=NUM_CLASSES, include_background=False, average='macro', input_format='index')

		self.ct_only = CT_ONLY
		if os.path.isfile("/dev/shm/ct_only") :
			with open("/dev/shm/ct_only", "r") as f :
				self.ct_only = int(f.read())

	def step(self, batch):
		logits, y = self(batch)

		ce_loss = self.ce_loss(logits, y.long())
		dice_loss = self.dice_loss(logits, y.long(), softmax=True)
		loss: torch.Tensor = 0.9 * ce_loss + 0.1 * dice_loss

		y_pred = logits.argmax(dim=1)
		dice_acc = self.dice(y_pred, y.long())

		return loss, dice_acc

	def training_step(self, batch, batch_idx):
		loss, dice = self.step(batch)
		self.log("train_loss", loss)
		# self.log("train_acc", acc, prog_bar=True)
		self.log("train_dice", dice, prog_bar=True)
		return loss

	def validation_step(self, batch, batch_idx):
		loss, dice = self.step(batch)
		self.log("val_loss", loss, prog_bar=True, sync_dist=True)
		# self.log("val_acc", acc, prog_bar=True, sync_dist=True)
		self.log("val_dice", dice, prog_bar=True, sync_dist=True)

	def test_step(self, batch, batch_idx):
		loss, dice = self.step(batch)
		self.log("test_loss", loss, sync_dist=True)
		# self.log("test_acc", acc, sync_dist=True)
		self.log("test_dice", dice, sync_dist=True)


class SegmentationInputAdapter(InputAdapter):
	def __init__(self, image_shape: Tuple[int, ...], num_frequency_bands: int):
		*spatial_shape, scan_depth = image_shape
		position_encoding = FourierPositionEncoding(spatial_shape, num_frequency_bands)

		super().__init__(num_input_channels=scan_depth + position_encoding.num_position_encoding_channels())
		self.image_shape = image_shape
		self.position_encoding = position_encoding

	def forward(self, x):
		b, *d = x.shape

		if tuple(d) != self.image_shape:
			raise ValueError(f"Input image shape {tuple(d)} different from required shape {self.image_shape}")

		x_enc = self.position_encoding(b)
		x = rearrange(x, "b ... c -> b (...) c")
		x = torch.cat([x, x_enc], dim=-1)
		return x


class SegmentationOutputAdapter(OutputAdapter):
	def __init__(
		self,
		num_classes: int,
		num_output_queries: int = 1,
		num_output_query_channels: Optional[int] = None,
		init_scale: float = 0.02,
		query_mode: str = "input",
		num_query_input_channels: Optional[int] = None,
		slabs_size: int = 1,
	):
		if query_mode not in ("input", "learned"):
			raise ValueError(f"Unknown query_mode {query_mode}")

		if num_output_query_channels is None:
			num_output_query_channels = 64 if query_mode == "input" else num_classes

		if query_mode == "learned":
			super().__init__(output_query=torch.empty(num_output_queries, num_output_query_channels), init_scale=init_scale)
		else:
			if num_query_input_channels is None:
				raise ValueError("query_mode='input' requires num_query_input_channels")
			super().__init__(output_query=torch.empty(0, num_output_query_channels), init_scale=init_scale)
			# Every output voxel (w, h, d) is queried with the adapted input token at (w, h) (all slab slices as
			# channels plus a Fourier position encoding) and an embedding of its slice index d.
			self.query_proj = nn.Linear(num_query_input_channels, num_output_query_channels)
			self.slice_embedding = nn.Parameter(torch.empty(slabs_size, num_output_query_channels).normal_(0.0, init_scale))

		self.query_mode = query_mode
		self.linear = nn.Linear(num_output_query_channels, num_classes)

	def output_query(self, x, x_adapted: Optional[torch.Tensor] = None):
		if self.query_mode == "learned":
			return super().output_query(x)
		q = self.query_proj(x_adapted)
		q = q[:, :, None, :] + self.slice_embedding
		return rearrange(q, "b n s c -> b (n s) c")

	def forward(self, x, x_adapted: Optional[torch.Tensor] = None):
		return self.linear(x).squeeze(dim=1)


class ScanSegmenter(PerceiverIO):
	def __init__(self, config: PerceiverConfig[SegmentationEncoderConfig, SegmentationDecoderConfig]):
		input_adapter = SegmentationInputAdapter(
			image_shape=config.encoder.image_shape, num_frequency_bands=config.encoder.num_frequency_bands
		)

		encoder_kwargs = config.encoder.base_kwargs()
		if encoder_kwargs["num_cross_attention_qk_channels"] is None:
			encoder_kwargs["num_cross_attention_qk_channels"] = input_adapter.num_input_channels

		encoder = PerceiverEncoder(
			input_adapter=input_adapter,
			num_latents=config.num_latents,
			num_latent_channels=config.num_latent_channels,
			activation_checkpointing=config.activation_checkpointing,
			activation_offloading=config.activation_offloading,
			**encoder_kwargs,
		)
		output_adapter = SegmentationOutputAdapter(
			num_classes=config.decoder.num_classes,
			num_output_queries=config.decoder.num_output_queries,
			num_output_query_channels=config.decoder.num_output_query_channels,
			init_scale=config.decoder.init_scale,
			query_mode=config.decoder.query_mode,
			num_query_input_channels=input_adapter.num_input_channels,
			slabs_size=config.decoder.slabs_size,
		)
		decoder = PerceiverDecoder(
			output_adapter=output_adapter,
			num_latent_channels=config.num_latent_channels,
			activation_checkpointing=config.activation_checkpointing,
			activation_offloading=config.activation_offloading,
			**config.decoder.base_kwargs(),
		)
		super().__init__(encoder, decoder)

		if config.params is None:
			pass
		elif os.path.isfile(config.params):
			self.load_state_dict(torch.load(config.params))
		else:
			raise ValueError("Cannot find pretrained model")

	def forward(self, x):
		if self.decoder.output_adapter.query_mode == "learned":
			return super().forward(x)
		x_latent, x_adapted = self.encoder(x, return_adapted_inputs=True)
		return self.decoder(x_latent, x_adapted=x_adapted)


class LitSegmentationMapper(LitMapper):
	def __init__(self, encoder: SegmentationEncoderConfig, decoder: SegmentationDecoderConfig, *args: Any, **kwargs: Any):
		super().__init__(encoder, decoder, *args, **kwargs)
		self.recursive_slices = self.hparams.recursive_slices
		self.overlap_slices = self.hparams.overlap_slices

		self.slabs_size = self.hparams.slabs_size

		self.slabs_start = self.hparams.slabs_start
		self.slabs_depth = self.hparams.slabs_depth
		# legacy_input_offset_bug=True reproduces the 2023 runs (inputs read from slice 0, labels from slabs_start),
		# for measuring what the misalignment cost; keep False otherwise
		self.input_offset = 0 if self.hparams.get("legacy_input_offset_bug", False) else self.slabs_start

		encoder.image_shape = (IMAGE_SIZE[1], IMAGE_SIZE[2], self.slabs_size+self.recursive_slices)
		decoder.num_output_queries = (IMAGE_SIZE[1] * IMAGE_SIZE[2] * self.slabs_size)
		decoder.slabs_size = self.slabs_size

		self.model = ScanSegmenter(
			PerceiverConfig(
				encoder=encoder,
				decoder=decoder,
				num_latents=self.hparams.num_latents,
				num_latent_channels=self.hparams.num_latent_channels,
				activation_checkpointing=self.hparams.activation_checkpointing,
				activation_offloading=self.hparams.activation_offloading,
				params=self.hparams.params,
			)
		)

		if self.overlap_slices > 0 :
			assert int(self.slabs_depth / self.overlap_slices) == (self.slabs_depth / self.overlap_slices), "depth of scan must be divisible by slab overlap"
		assert int(self.slabs_depth / self.slabs_size) == (self.slabs_depth / self.slabs_size), "depth of scan must be divisible by slab size"

		# -1 as first slab is double the height due to having nothing to overlap with
		# the second part of the last slab will have no overlap on the bottom half
		self.slab_iterations = (self.slabs_depth // (self.slabs_size - self.overlap_slices)) - (1 if (self.slabs_size // 2 == self.overlap_slices) else 0)

	def forward(self, batch):
		x: torch.Tensor = batch["image"]

		b, *_ = x.shape
		
		full_results: torch.Tensor = torch.zeros((b, NUM_CLASSES, IMAGE_SIZE[1], IMAGE_SIZE[2], self.slabs_depth), device=x.device)
		prev_recursion_predictions: torch.Tensor = torch.zeros((b, IMAGE_SIZE[1], IMAGE_SIZE[2], self.recursive_slices), device=x.device, dtype=x.dtype)

		for i in range(self.slab_iterations) :
			offset = i * self.slabs_size

			slab_overlap_const = self.overlap_slices*i

			# No need to add slab start as full_results will always be slabs_depth sized 
			start_location = (offset-slab_overlap_const)
			end_location = (self.slabs_size+offset-slab_overlap_const)

			# print("start :=", start_location)
			# print("end :=", end_location)

			current_inputs: torch.Tensor = torch.zeros((b, IMAGE_SIZE[1], IMAGE_SIZE[2], self.slabs_size+self.recursive_slices), device=x.device)
			
			current_inputs[:,:,:,:self.recursive_slices] = prev_recursion_predictions
			# start/end index the slabs_depth-sized output; the input must be read from the same slices as the
			# labels, i.e. offset by slabs_start (since commit 262b6bf inputs were read from slice 0 while labels
			# were cropped from slabs_start, misaligning image and label by slabs_start slices)
			current_inputs[:,:,:,self.recursive_slices:(self.slabs_size+self.recursive_slices)] = x[:,:,:,self.input_offset+start_location:self.input_offset+end_location]

			logits: torch.Tensor = None
			if self.training and torch.is_grad_enabled() :
				logits = torch.utils.checkpoint.checkpoint(self.model, current_inputs, use_reentrant=False)
			else :
				logits = self.model(current_inputs)

			logits = torch.reshape(logits, [b, *x.shape[1:-1], self.slabs_size, NUM_CLASSES])
			logits = torch.einsum("b w h d c -> b c w h d", logits)

			# always just add logits as otherwise previous logits will be overwritten.
			# addition means that no averaging has to take place and the maxes/predictions
			# will be correct and efficient
			full_results[:,:,:,:,start_location:end_location] += logits
			if self.recursive_slices > 0 :
				# fed back scaled to [0, 1]: raw class indices 0..15 sat next to [0, 1] intensities
				prev_recursion_predictions[:,:,:,:] = torch.argmax(logits[:,:,:,:,-self.recursive_slices:], dim=1).to(x.dtype) / (NUM_CLASSES - 1)

		y = batch["label"]
		if y is not None :
			y = y[:,:,:,self.slabs_start:self.slabs_start+self.slabs_depth]

		return full_results, y
