try:
    # The image classifier needs the optional `image`/`text` extras (transformers); the segmentation models only
    # need `perceiver.model.image.common`, which must stay importable without them.
    from perceiver.model.image.classifier import ImageEncoderConfig, ImageInputAdapter  # noqa: F401
except ImportError:  # pragma: no cover
    pass
