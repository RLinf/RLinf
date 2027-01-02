# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import sys

from omegaconf import DictConfig, OmegaConf


def _import_summary_writer():
    """Import torch SummaryWriter without dlopening TensorFlow.

    ``torch.utils.tensorboard._embedding`` accesses ``tensorboard.compat.tf``,
    which imports TensorFlow whenever it is installed. TensorFlow's bundled
    protobuf/absl then collides with Ray's protobuf 6.x and SIGSEGVs in
    ``ExtensionSet::RegisterMessageExtension``. This is systematic on Ascend:
    CPU TensorFlow actually loads, whereas CUDA TensorFlow often fails earlier
    with ``ImportError`` and TensorBoard falls back to its stub.
    """
    loaded_tensorflow = sys.modules.get("tensorflow")
    if loaded_tensorflow is not None:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter

    blocked = "tensorflow" not in sys.modules
    if blocked:
        # Official way to make ``import tensorflow`` raise ModuleNotFoundError.
        sys.modules["tensorflow"] = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter
    finally:
        if blocked:
            sys.modules.pop("tensorflow", None)


class _TensorboardLogger:
    def __init__(self, log_path):
        self.writer = _import_summary_writer()(log_path)

    def log(self, data: dict[str, float], step: int) -> None:
        for key, value in data.items():
            self.writer.add_scalar(key, value, step)

    def finish(self):
        self.writer.close()


class MetricLogger:
    supported_logger = ["wandb", "swanlab", "tensorboard"]

    def __init__(self, cfg: DictConfig):
        self._all_loggers = []
        self._worker_loggers: dict[tuple[str, int], dict] = {}
        self.cfg = cfg
        logger_cfg = cfg.runner.logger

        self.log_path = logger_cfg.get("log_path", "logs")
        self.project_name = logger_cfg.get("project_name", "rlinf")
        self.experiment_name = logger_cfg.get("experiment_name", "default")
        self.per_worker_log = bool(cfg.runner.get("per_worker_log", False))
        self.per_worker_log_root = cfg.runner.get(
            "per_worker_log_path"
        ) or os.path.join(self.log_path, "worker_logs")

        logger_backends = logger_cfg.get("logger_backends", ["tensorboard"])
        if isinstance(logger_backends, str):
            self.logger_backends = [logger_backends]
        elif logger_backends is None:
            self.logger_backends = []
        else:
            self.logger_backends = logger_backends

        self.wandb_proxy = logger_cfg.get("wandb_proxy", None)
        self.wandb_entity = logger_cfg.get("wandb_entity", None)
        self.swanlab_mode = logger_cfg.get("swanlab_mode", "cloud")
        if len(self.logger_backends) > 0:
            assert all(
                backend in self.supported_logger for backend in self.logger_backends
            ), f"Unsupported logger backend: {self.logger_backends}"
        if self.per_worker_log and "swanlab" in self.logger_backends:
            raise ValueError(
                "runner.per_worker_log=True is not supported with the 'swanlab' "
                "backend because SwanLab allows only one active run per process; "
                f"got logger_backends={list(self.logger_backends)}. "
                "Use 'wandb' or 'tensorboard' instead."
            )

        self.config = OmegaConf.to_container(cfg, resolve=True)
        self.logger = self._create_logger_bundle(
            log_path=self.log_path,
            experiment_name=self.experiment_name,
            log_path_suffix="all" if self.per_worker_log else "",
        )

    def _create_logger_bundle(
        self, log_path: str, experiment_name: str, log_path_suffix: str = ""
    ) -> dict:
        logger = {}
        try:
            if "wandb" in self.logger_backends:
                import wandb

                wandb_log_path = os.path.join(log_path, "wandb", log_path_suffix)
                os.makedirs(wandb_log_path, exist_ok=True)

                settings = None
                if self.wandb_proxy:
                    settings = wandb.Settings(https_proxy=self.wandb_proxy)
                # Use create_new when per-worker runs coexist in one process;
                # reinit=True finishes prior active runs.
                reinit = "create_new" if self.per_worker_log else True
                try:
                    logger["wandb"] = wandb.init(
                        entity=self.wandb_entity,
                        project=self.project_name,
                        name=experiment_name,
                        config=self.config,
                        settings=settings,
                        dir=wandb_log_path,
                        reinit=reinit,
                    )
                except (ValueError, TypeError) as exc:
                    if self.per_worker_log and "reinit" in str(exc).lower():
                        raise RuntimeError(
                            "runner.per_worker_log=True with the 'wandb' backend "
                            "requires wandb>=0.19.10 supporting reinit='create_new'."
                        ) from exc
                    raise

            if "swanlab" in self.logger_backends:
                import swanlab

                swanlab_log_path = os.path.join(log_path, "swanlab", log_path_suffix)
                os.makedirs(swanlab_log_path, exist_ok=True)

                logger["swanlab"] = swanlab.init(
                    project=self.project_name,
                    experiment_name=experiment_name,
                    config=self.config,
                    logdir=swanlab_log_path,
                    mode=self.swanlab_mode,
                )

            if "tensorboard" in self.logger_backends:
                tensorboard_log_path = os.path.join(
                    log_path, "tensorboard", log_path_suffix
                )
                os.makedirs(tensorboard_log_path, exist_ok=True)

                config_yaml_path = os.path.join(tensorboard_log_path, "config.yaml")
                OmegaConf.save(self.cfg, config_yaml_path, resolve=True)

                logger["tensorboard"] = _TensorboardLogger(tensorboard_log_path)
        except Exception:
            from rlinf.utils.logging import get_logger

            for backend_name, logger_instance in logger.items():
                try:
                    logger_instance.finish()
                except Exception as cleanup_exc:
                    get_logger().warning(
                        f"Failed to close '{backend_name}' logger during rollback: {cleanup_exc}"
                    )
            raise

        self._all_loggers.append(logger)
        return logger

    def _get_scoped_logger(self, worker_group_name: str, rank: int) -> dict:
        key = (worker_group_name, int(rank))
        if key in self._worker_loggers:
            return self._worker_loggers[key]

        scoped_log_path = os.path.join(
            self.per_worker_log_root,
            worker_group_name,
            f"rank_{int(rank)}",
        )
        scoped_experiment_name = (
            f"{self.experiment_name}-{worker_group_name}-rank_{int(rank)}"
        )
        scoped_logger = self._create_logger_bundle(
            log_path=scoped_log_path,
            experiment_name=scoped_experiment_name,
        )
        self._worker_loggers[key] = scoped_logger
        return scoped_logger

    def log(
        self,
        data,
        step,
        backend=None,
        worker_group_name: str | None = None,
        rank: int | None = None,
    ):
        target_logger = self.logger
        if self.per_worker_log and worker_group_name is not None and rank is not None:
            target_logger = self._get_scoped_logger(
                worker_group_name=worker_group_name,
                rank=rank,
            )
        for default_backend, logger_instance in target_logger.items():
            if backend is None or default_backend in backend:
                logger_instance.log(data=data, step=step)

    def log_table(self, df_data, name, step):
        if "wandb" in self.logger_backends:
            import wandb

            table = wandb.Table(dataframe=df_data)
            self.logger["wandb"].log({name: table}, step=step)
        else:
            raise ValueError(f"Unsupported log table for {self.logger_backends}")

    def __del__(self):
        self.finish()

    def finish(self):
        loggers = self._all_loggers
        self._all_loggers = []
        self._worker_loggers.clear()
        first_error = None
        for logger in loggers:
            for logger_instance in logger.values():
                try:
                    logger_instance.finish()
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
        if first_error is not None:
            raise first_error
