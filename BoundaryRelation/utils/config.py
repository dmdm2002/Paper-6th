from pathlib import Path
import yaml


def get_configs(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def save_configs(config, path):
    Path(path).write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
