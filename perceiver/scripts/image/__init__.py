try:
    import s3fs  # noqa: F401  (upstream workaround for fsspec import order)
except ImportError:  # pragma: no cover
    pass

from perceiver.data.image.mnist import MNISTDataModule
