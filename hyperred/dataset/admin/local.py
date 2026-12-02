from HperRED.paths import PRETRAIN_DATA_ROOT


class EnvironmentSettings:
    def __init__(self):
        self.pretrain_dir = str(PRETRAIN_DATA_ROOT)


def env_settings():
    return EnvironmentSettings()
