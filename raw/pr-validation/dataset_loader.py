def load_training_dataset(dataset_path, *, default_loader, **_):
    return default_loader(dataset_path)
