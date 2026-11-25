"""Canonical paired-case dataset exporter."""

__all__ = ["export_dataset"]


def __getattr__(name: str):
    if name == "export_dataset":
        from .export import export_dataset
        return export_dataset
    raise AttributeError(name)
