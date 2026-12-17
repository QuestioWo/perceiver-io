try:
    import s3fs  # noqa: F401  (upstream workaround for fsspec import order)
except ImportError:  # pragma: no cover
    pass

from perceiver.data.text import (
    BookCorpusDataModule,
    Enwik8DataModule,
    ImdbDataModule,
    WikiBookDataModule,
    WikipediaDataModule,
    WikiTextDataModule,
)
