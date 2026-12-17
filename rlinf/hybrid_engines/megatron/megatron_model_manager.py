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

import gc
import importlib.util
import inspect
import itertools
import os
from contextlib import contextmanager, nullcontext
from functools import partial
from typing import TYPE_CHECKING, Any, Iterator, Optional

import megatron
import torch
from megatron.core import tensor_parallel
from omegaconf import DictConfig

from rlinf.config import build_config, build_transformer_config
from rlinf.models.tokenization.hf import hf_tokenizer
from rlinf.scheduler import Worker
from rlinf.utils.attention import resolve_attn_implementation
from rlinf.utils.flops import FLOPSCalculator, ModelConfig
from rlinf.utils.initialize import initialize_megatron, set_megatron_args
from rlinf.utils.logging import get_logger
from rlinf.utils.profiler import PyTorchProfiler, PyTorchProfilerFunc
from rlinf.utils.utils import clear_memory

from .utils import (
    model_packs_inputs,
    postprocess_packed_seqs,
    prepare_full_model_inputs,
    preprocess_packed_seqs,
    recover_left_padding,
    remove_left_padding,
    tensor_rm_left_padding,
)

try:
    from megatron.core import parallel_state
    from megatron.core.distributed import DistributedDataParallel as DDP
    from megatron.core.enums import ModelType
    from megatron.core.model_parallel_config import ModelParallelConfig
    from megatron.core.models.gpt import GPTModel as MCoreGPTModel
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_decoder_block_spec,
        get_gpt_layer_local_spec,
        get_gpt_layer_with_transformer_engine_spec,
    )
    from megatron.core.optimizer import ChainedOptimizer
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer.module import Float16Module as MCoreFloat16Module

    HAVE_MEGATRON_CORE = True

except (ImportError, ModuleNotFoundError) as e:
    HAVE_MEGATRON_CORE = False
    raise ImportError("Could not import megatron.core") from e
try:
    from megatron.legacy.model import Float16Module
except ImportError:
    try:
        from megatron.core.transformer.module import Float16Module
    except ImportError as e:
        raise ImportError("Could not import Float16Module from megatron") from e
from megatron.core.optimizer import get_megatron_optimizer
from megatron.training.checkpointing import load_checkpoint, save_checkpoint
from megatron.training.training import (
    get_args,
    get_optimizer_param_scheduler,
    preprocess_common_state_dict,
    setup_model_and_optimizer,
    unwrap_model,
)

try:
    import transformer_engine
    from transformer_engine.pytorch import module as te_module

    HAVE_TE = True
    HAVE_TE_MODULE = True
except ImportError:
    transformer_engine = None
    te_module = None
    HAVE_TE = False
    HAVE_TE_MODULE = False

HAVE_TE = HAVE_TE and HAVE_TE_MODULE

if TYPE_CHECKING:
    pass

# Check if FUSCO is available

try:
    from fusco import FUSCOLibrary

    if importlib.util.find_spec("idxtools") is None:
        raise ImportError

    so_file = os.environ.get("FUSCO_SO_PATH", "libfusco.so")
    fusco_lib = FUSCOLibrary(so_file)
    HAVE_FUSCO = True
except Exception:
    fusco_lib = None
    HAVE_FUSCO = False


def get_specs(spec_name, transformer_config=None, use_te=False):
    if use_te and spec_name == "":
        spec_name = "te_gpt"

    num_experts = transformer_config.num_moe_experts if transformer_config else None
    moe_grouped_gemm = (
        transformer_config.moe_grouped_gemm if transformer_config else False
    )

    name_spec_dict = {
        "decoder_gpt": get_gpt_decoder_block_spec(transformer_config, use_te),
        "local_gpt": get_gpt_layer_local_spec(num_experts, moe_grouped_gemm),
        "te_gpt": get_gpt_layer_with_transformer_engine_spec(
            num_experts, moe_grouped_gemm, qk_layernorm=transformer_config.qk_layernorm
        ),
    }
    if spec_name not in name_spec_dict:
        raise ValueError(f"Spec name '{spec_name}' is not recognized.")
    return name_spec_dict[spec_name]


# copied from verl
class LinearForLastLayer(torch.nn.Linear):
    def __init__(
        self,
        input_size,
        output_size,
        *,
        sequence_parallel,
        bias=False,  # TODO changed bias to False for temporary convenience
        weight_init: str = "normal",
        init_std: float = 0.02,
    ):
        """Initialize a critic projection with normal or zero weights."""
        if weight_init not in ("normal", "zero"):
            raise ValueError(
                f"Expected value head initialization to be 'normal' or 'zero', got {weight_init!r}."
            )
        super().__init__(in_features=input_size, out_features=output_size, bias=bias)
        self.sequence_parallel = sequence_parallel
        if self.sequence_parallel:
            self.weight.sequence_parallel = True
        if weight_init == "normal":
            torch.nn.init.normal_(self.weight, mean=0.0, std=init_std)
        else:
            torch.nn.init.zeros_(self.weight)
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

    def forward(
        self,
        input_,
        weight=None,
        runtime_gather_output=None,
    ):
        logits = super().forward(input_)
        logits = logits.float()
        if self.sequence_parallel:
            logits = tensor_parallel.gather_from_sequence_parallel_region(
                logits, tensor_parallel_output_grad=False
            )
        return logits, None


def patch_load_checkpoint_to_be_non_strict(enable: bool):
    @contextmanager
    def context():
        load_checkpoint_orig = megatron.training.training.load_checkpoint
        load_checkpoint_patched = partial(load_checkpoint_orig, strict=False)
        megatron.training.training.load_checkpoint = load_checkpoint_patched
        yield
        megatron.training.training.load_checkpoint = load_checkpoint_orig

    if enable:
        return context()
    else:
        return nullcontext()


@torch.no_grad()
def _broadcast_shared_embeddings(bridge, model):
    """Populate all local copies of tied embeddings across virtual stages."""
    from megatron.bridge.models.conversion.model_bridge import _get_embedding_group
    from megatron.bridge.models.conversion.utils import unwrap_model as unwrap_bridge

    chunks = unwrap_bridge(model)
    language = [getattr(chunk, "language_model", chunk) for chunk in chunks]
    config = chunks[0].config
    if not bridge._share_embeddings_and_output_weights(config):
        return
    if config.pipeline_model_parallel_size == 1:
        return
    group = _get_embedding_group(model)
    if group is None:
        return
    ranks = torch.distributed.get_process_group_ranks(group)
    if torch.distributed.get_rank() not in ranks:
        return

    weights = []
    for chunk in language:
        embedding = getattr(chunk, "embedding", None)
        if embedding is not None and hasattr(embedding, "word_embeddings"):
            weights.append(embedding.word_embeddings.weight)
        output = getattr(chunk, "output_layer", None)
        if output is not None and output.weight is not None:
            weights.append(output.weight)
    # The embedding group consists of the input, output and MTP weight owners.
    assert weights, "Expected an embedding or output weight on an embedding-group rank."
    torch.distributed.broadcast(weights[0].data, src=ranks[0], group=group)
    for weight in weights[1:]:
        weight.copy_(weights[0])


@contextmanager
def _bridge_shared_embeddings():
    """Use VP-aware tied-weight loading while Bridge constructs the model."""
    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge

    original = MegatronModelBridge._broadcast_shared_embeddings
    MegatronModelBridge._broadcast_shared_embeddings = _broadcast_shared_embeddings
    try:
        yield
    finally:
        MegatronModelBridge._broadcast_shared_embeddings = original


def sync_overridden_lr_scheduler_param_groups(
    optimizer: Any, lr_scheduler: Any
) -> None:
    """Propagate overridden scheduler ``min_lr``/``max_lr`` into optimizer param_groups.

    Megatron's ``optimizer.load_state_dict`` restores checkpoint-era ``min_lr``
    and ``max_lr`` on each param group even when ``override_opt_param_scheduler``
    is enabled, shadowing the new scheduler config unless updated and stepped.
    """
    if optimizer is None or lr_scheduler is None:
        return

    sched_min_lr = float(lr_scheduler.min_lr)
    sched_max_lr = float(lr_scheduler.max_lr)

    visited_opts: set[int] = set()
    visited_pgs: set[int] = set()
    all_opts: list[Any] = []
    queue: list[Any] = [optimizer]
    while queue:
        opt = queue.pop(0)
        if opt is None or id(opt) in visited_opts:
            continue
        visited_opts.add(id(opt))
        all_opts.append(opt)
        for pg in opt.param_groups or ():
            if not isinstance(pg, dict) or id(pg) in visited_pgs:
                continue
            visited_pgs.add(id(pg))
            lr_mult = float(pg.get("lr_mult", 1.0))
            if "min_lr" in pg:
                pg["min_lr"] = sched_min_lr * lr_mult
            if "max_lr" in pg:
                pg["max_lr"] = sched_max_lr * lr_mult
        for attr in ("chained_optimizers", "sub_optimizers", "cpu_optimizers"):
            nested = getattr(opt, attr, None)
            if nested:
                queue.extend(nested)
        for attr in ("optimizer", "gpu_optimizer"):
            nested = getattr(opt, attr, None)
            if nested is not None and nested is not opt:
                queue.append(nested)

    lr_scheduler.step(increment=0)
    for opt in all_opts:
        sync_pg_fn = getattr(opt, "_sync_hdo_param_groups_to_sub_optimizers", None)
        if callable(sync_pg_fn):
            sync_pg_fn()


@contextmanager
def _patch_mcore_cpu_offload_checkpoint_load(enable: bool):
    """Work around Megatron-Core 0.18 CPU-offload optimizer checkpoint resume bugs.

    1. ``HybridDeviceOptimizer`` omits native-fp32 parameters (e.g. Qwen3.5
       GatedDeltaNet parameters) from ``param_to_fp32_param``, causing
       ``_update_fp32_params_by_new_state`` to raise ``KeyError``.
    2. ``DistributedOptimizer._set_main_param_and_optimizer_states`` indexes
       ``tensors[key]`` for every tensor key in ``optim_state`` (including
       ``step`` and ``master_param``), whereas DP-zero scatter only delivers
       ``('param', 'exp_avg', 'exp_avg_sq')`` and does not mirror ``main_param``
       back to ``param_to_inner_param``.
    """
    if not enable:
        yield
        return

    hdo_cls = None
    orig_hdo_update = None
    dist_opt_cls = None
    orig_set_states = None
    try:
        from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import (
            HybridDeviceOptimizer,
        )

        hdo_cls = HybridDeviceOptimizer
        orig_hdo_update = hdo_cls._update_fp32_params_by_new_state

        def _safe_update_fp32_params_by_new_state(hdo_self):
            if not hdo_self.param_update_in_fp32:
                return
            for param, param_state in hdo_self.state.items():
                if "master_param" not in param_state:
                    continue
                fp32_param = hdo_self.param_to_fp32_param.get(
                    param, hdo_self.param_to_inner_param.get(param)
                )
                if fp32_param is not None:
                    fp32_param.data.copy_(param_state["master_param"])

        hdo_cls._update_fp32_params_by_new_state = _safe_update_fp32_params_by_new_state
    except ImportError:
        pass
    try:
        from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

        dist_opt_cls = DistributedOptimizer
        orig_set_states = dist_opt_cls._set_main_param_and_optimizer_states

        def _safe_set_main_param_and_optimizer_states(
            dist_opt_self, model_param, tensors
        ):
            if (
                getattr(dist_opt_self.ddp_config, "use_custom_fsdp", False)
                or dist_opt_self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
            ):
                return orig_set_states(dist_opt_self, model_param, tensors)
            group_index, group_order = dist_opt_self.model_param_group_index_map[
                model_param
            ]
            main_param = dist_opt_self.optimizer.param_groups[group_index]["params"][
                group_order
            ]
            optim_state = dist_opt_self.optimizer.state[main_param]
            dst_tensors = {"param": main_param}
            for state_key, state_tensor in optim_state.items():
                if isinstance(state_tensor, torch.Tensor):
                    dst_tensors[state_key] = state_tensor
            with torch.no_grad():
                for key, dst in dst_tensors.items():
                    if key == "step":
                        continue
                    if key == "master_param":
                        dst.data.copy_(tensors["param"])
                        continue
                    dst.data.copy_(tensors[key])
                if hasattr(dist_opt_self.optimizer, "param_to_inner_param"):
                    inner_param = dist_opt_self.optimizer.param_to_inner_param.get(
                        main_param
                    )
                    if inner_param is not None and inner_param is not main_param:
                        inner_param.data.copy_(main_param.data)

        dist_opt_cls._set_main_param_and_optimizer_states = (
            _safe_set_main_param_and_optimizer_states
        )
    except ImportError:
        pass
    try:
        yield
    finally:
        if hdo_cls is not None and orig_hdo_update is not None:
            hdo_cls._update_fp32_params_by_new_state = orig_hdo_update
        if dist_opt_cls is not None and orig_set_states is not None:
            dist_opt_cls._set_main_param_and_optimizer_states = orig_set_states


def _mtp_logits_output_processor(
    hidden_states, output_layer, output_weight, runtime_gather_output, scale_logits, **_
):
    """Return logits with Megatron's MTP auxiliary loss attached."""
    logits, _ = output_layer(
        hidden_states, weight=output_weight, runtime_gather_output=runtime_gather_output
    )
    return scale_logits(logits).transpose(0, 1).contiguous()


def _install_mtp_logits_processor(model):
    """Keep language model outputs as logits when MTP training supplies labels."""
    from megatron.core.models.gpt.gpt_model import GPTModel

    for chunk in model:
        language_model = unwrap_model(chunk)
        if model_packs_inputs(chunk):
            language_model = language_model.language_model
        if isinstance(language_model, GPTModel) and language_model.mtp_process:
            # Bridge forward does not forward output_processor to _postprocess.
            language_model._postprocess = partial(
                language_model._postprocess,
                output_processor=_mtp_logits_output_processor,
            )


class MegatronModelManager:
    """
    Megatron Model Manager for RL training
    """

    def __init__(self, cfg: DictConfig):
        if not HAVE_MEGATRON_CORE:
            raise ImportError(
                "Megatron-core was not found. Please see the RLinf README for installation instructions."
            )

        self.tokenizer = hf_tokenizer(cfg.tokenizer.tokenizer_model)

        initialize_megatron(cfg)

        self.transformer_config = build_transformer_config(cfg.model)

        self._cfg = cfg
        self.mbridge = cfg.megatron.get("mbridge", False)
        self.trains_mtp = False

        self.mcore_gpt = cfg.mcore_gpt
        self.spec_name = cfg.spec_name
        self.distributed_adam_offload_manager = None
        self._logger = get_logger()

        if torch.distributed.get_rank() == 0:
            self._logger.info(f"{self.transformer_config}")

        self.checkpoint_context = self._get_checkpoint_context()

        if self._cfg.megatron.use_hf_ckpt:
            if self.mbridge:
                if hasattr(self, "megatron_type") and self.megatron_type == "sft":
                    self._cfg.megatron.load = self._cfg.model.model_path
                else:
                    self._cfg.megatron.load = (
                        self._cfg.megatron.ckpt_convertor.hf_model_path
                    )
            else:
                self._cfg.megatron.load = self._cfg.megatron.ckpt_convertor.save_path

        config = build_config(ModelConfig, cfg.model)
        self.flops_calculator = FLOPSCalculator(config)

        # In AUTO mode, the actor will occupy all GPUs for initialization, but not all Megatron processes will be in the running state.
        self.is_running = True

        self.is_dedicated_critic_model = self._cfg.get("use_critic_model", False)
        self.lm_head_chunk_size = (
            0
            if self.is_dedicated_critic_model
            else self._cfg.model.get("lm_head_chunk_size", 0)
        )

        self.is_weight_offloaded = False
        self.is_grad_offloaded = False
        self.is_optimizer_offloaded = False
        self.offload_weight = bool(self._cfg.get("offload_weight", False))
        self.offload_grad = bool(self._cfg.get("offload_grad", False))
        self.offload_optimizer = bool(self._cfg.get("offload_optimizer", False))

        # Patch Megatron MoE token dispatcher if FUSCO is available and conditions are met
        self.patch_megatron_moe_dispatcher()

    def patch_megatron_moe_dispatcher(self):
        if HAVE_FUSCO:
            from rlinf.utils.patcher import Patcher

            Patcher.clear()
            Patcher.add_patch(
                "megatron.core.transformer.moe.token_dispatcher.MoEAlltoAllTokenDispatcher",
                "rlinf.hybrid_engines.megatron.token_dispatcher.MoEAlltoAllTokenDispatcher",
            )
            Patcher.apply()

            self._logger.info(
                "FUSCO library loaded successfully, Megatron MoE token dispatcher patched"
            )

    def setup_model_and_optimizer(self, model_type=ModelType.encoder_or_decoder):
        """Setup model and optimizer."""
        set_megatron_args(self._cfg)
        if self.mbridge:
            self.model, self.optimizer, self.lr_scheduler = (
                self.setup_mbridge_model_and_optimizer()
            )
        else:
            # if it is the critic model, then we must set the strict parameter
            # of load_checkpoint to false, because we replaced
            # the output layer of the critic model to value head,
            # resulting in a mismatch with the checkpoint.
            enable_none_strict = self.is_dedicated_critic_model
            with patch_load_checkpoint_to_be_non_strict(enable=enable_none_strict):
                self.model, self.optimizer, self.lr_scheduler = (
                    setup_model_and_optimizer(
                        model_provider_func=self.model_provider_func,
                        model_type=model_type,
                        checkpointing_context=self.checkpoint_context,
                    )
                )

    def _validate_mbridge_provider(self, provider) -> None:
        pass

    def setup_mbridge_model_and_optimizer(self):
        # Init megatron bridge
        from megatron.bridge import AutoBridge
        from megatron.bridge.training.config import DistributedDataParallelConfig

        self.bridge = AutoBridge.from_hf_pretrained(
            self._cfg.megatron.load,
            trust_remote_code=True,
        )
        provider = self.bridge.to_megatron_provider(load_weights=True)
        from dataclasses import fields

        provider_field_names = {f.name for f in fields(type(provider))}
        mrope_section = getattr(provider, "mrope_section", [16, 24, 24])
        position_embedding_type = getattr(provider, "position_embedding_type", "mrope")

        # Set the provider field with the RLinf transformer_config.
        # Only override user-controllable runtime fields
        # e.g. multi_latent_attention=True -> False
        _model_type = getattr(self._cfg.model, "model_type", None)
        self.trains_mtp = _model_type == "qwen3_5" and bool(
            self._cfg.model.get("load_mtp", False)
        )
        custom_override_keys = set(
            (self._cfg.model.get("mcore_customization_config") or {}).keys()
        )
        unknown_provider_keys = sorted(custom_override_keys - provider_field_names)
        if unknown_provider_keys:
            raise ValueError(
                f"mcore_customization_config field(s) {unknown_provider_keys} are "
                f"not supported by {type(provider).__name__}."
            )
        if _model_type in ("deepseek_v3", "glm4_moe_lite", "qwen3_5"):
            _mbridge_user_override_fields = {
                "fp16",
                "bf16",
                "params_dtype",
                "recompute_granularity",
                "recompute_method",
                "recompute_num_layers",
                "sequence_parallel",
                "tensor_model_parallel_size",
                "pipeline_model_parallel_size",
                "virtual_pipeline_model_parallel_size",
                "expert_model_parallel_size",
                "context_parallel_size",
                "gradient_accumulation_fusion",
                "moe_aux_loss_coeff",
                "moe_router_bias_update_rate",
            }
            for name in provider_field_names:
                if not hasattr(self.transformer_config, name):
                    continue
                if name in _mbridge_user_override_fields:
                    # Runtime/training field: user override is legitimate.
                    setattr(provider, name, getattr(self.transformer_config, name))
        else:
            for name in provider_field_names:
                if hasattr(self.transformer_config, name):
                    setattr(provider, name, getattr(self.transformer_config, name))

        # Preserve HF/provider-specific multimodal rope values.
        provider.mrope_section = mrope_section
        provider.position_embedding_type = position_embedding_type
        if hasattr(provider, "vision_config"):
            provider.vision_config._attn_implementation = resolve_attn_implementation()
        if _model_type == "qwen3_5":
            text_config = provider.hf_text_config
            if self.trains_mtp:
                mtp_layers = text_config.mtp_num_hidden_layers
                assert (
                    mtp_layers == 1 and not text_config.mtp_use_dedicated_embeddings
                ), "Qwen3.5 weight sync requires one MTP layer with shared embeddings."
                provider.mtp_num_layers = mtp_layers
                provider.mtp_loss_scaling_factor = self._cfg.model.get(
                    "mtp_loss_scaling_factor", 0.1
                )
            else:
                provider.mtp_num_layers = 0
                # Bridge exports the HF config alongside the loaded parameters.
                text_config.mtp_num_hidden_layers = 0

        # the Mbridge run the qwen3-vl-moe model will freeze the language model and vision model by default.
        provider.freeze_language_model = getattr(
            self._cfg.model, "freeze_language_model", False
        )
        provider.freeze_vision_model = getattr(
            self._cfg.model, "freeze_vision_model", False
        )
        provider.freeze_vision_projection = getattr(
            self._cfg.model, "freeze_vision_projection", False
        )

        if (
            getattr(self._cfg.model, "decoder_first_pipeline_num_layers", None)
            is not None
        ):
            provider.num_layers_in_first_pipeline_stage = (
                self._cfg.model.decoder_first_pipeline_num_layers
            )
        if (
            getattr(self._cfg.model, "decoder_last_pipeline_num_layers", None)
            is not None
        ):
            provider.num_layers_in_last_pipeline_stage = (
                self._cfg.model.decoder_last_pipeline_num_layers
            )

        for name in custom_override_keys:
            setattr(provider, name, getattr(self.transformer_config, name))

        if self._rank == 0:
            self._logger.info(f"Mbridge Set Provider: {provider}")

        provider.finalize()
        self.provider = provider
        self._validate_mbridge_provider(provider)
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=self._cfg.optim.use_distributed_optimizer,
            overlap_grad_reduce=self._cfg.optim.get("overlap_grad_reduce", False),
            overlap_param_gather=self._cfg.optim.get("overlap_param_gather", False),
            check_for_nan_in_grad=True,
            grad_reduce_in_fp32=bool(
                self._cfg.megatron.get("accumulate_allreduce_grads_in_fp32", True)
            ),
        )
        ddp_config.finalize()

        # Get Megatron Model
        if self.lm_head_chunk_size and not self.is_dedicated_critic_model:
            from rlinf.hybrid_engines.megatron.output_projection import (
                install_chunked_projection,
            )

            def prepare(models):
                for m in models:
                    install_chunked_projection(m, bridge=True)
                return models

            self.provider.register_pre_wrap_hook(prepare)
        with _bridge_shared_embeddings():
            model = self.provider.provide_distributed_model(ddp_config=ddp_config)
        if self.trains_mtp:
            _install_mtp_logits_processor(model)

        args = get_args()
        from megatron.training.training import get_megatron_optimizer_config

        config, config_overrides = get_megatron_optimizer_config(args)

        # Get Megatron Optimizer
        optimizer = get_megatron_optimizer(
            config,
            model,
            config_overrides=config_overrides,
            use_gloo_process_groups=args.enable_gloo_process_groups,
        )
        # Get Megatron Optimizer Param Scheduler
        lr_scheduler = get_optimizer_param_scheduler(optimizer)

        return model, optimizer, lr_scheduler

    def model_provider_func(self, pre_process, post_process, config=None, **kwargs):
        """Model depends on pipeline paralellism.

        Args:
            pre_process: Whether this rank holds the embedding.
            post_process: Whether this rank holds the output layer.
            config: Transformer config Megatron built from its own args, passed
                from 0.17 on. Ignored: RLinf derives ``self.transformer_config``
                from its own YAML, which is what the rest of the manager uses.
            **kwargs: Other arguments Megatron added in 0.17 (``vp_stage``,
                ``pg_collection``). Forwarded when the installed Megatron's model
                accepts them, so virtual pipeline stages and process groups stay
                correct without breaking 0.13.
        """
        use_te = HAVE_TE

        if self.mcore_gpt:
            mcore_kwargs = {
                key: value
                for key, value in kwargs.items()
                if value is not None
                and key in inspect.signature(MCoreGPTModel.__init__).parameters
            }
            model = MCoreGPTModel(
                config=self.transformer_config,
                transformer_layer_spec=get_specs(
                    self.spec_name,
                    self.transformer_config,
                    use_te,
                ),
                vocab_size=self._cfg.model.padded_vocab_size,
                max_sequence_length=self._cfg.model.max_position_embeddings,
                pre_process=pre_process,
                post_process=post_process,
                parallel_output=True,
                share_embeddings_and_output_weights=self._cfg.model.share_embeddings_and_output_weights,
                position_embedding_type=self._cfg.model.position_embedding_type,
                rotary_percent=self._cfg.model.rotary_percentage,
                seq_len_interpolation_factor=self._cfg.model.seq_len_interpolation_factor,
                rotary_base=self._cfg.model.rotary_base,
                **mcore_kwargs,
            )

        else:
            from megatron.legacy.model.gpt_model import GPTModel

            config = build_config(ModelParallelConfig, self._cfg.model)
            setattr(config, "hidden_size", self._cfg.model.hidden_size)

            model = GPTModel(
                config=config,
                num_tokentypes=0,
                parallel_output=True,
                pre_process=pre_process,
                post_process=post_process,
            )

        if self.is_dedicated_critic_model and post_process:
            # replace lm head with value head if this is a critic model
            model.output_layer = LinearForLastLayer(
                input_size=self._cfg.model.hidden_size,
                output_size=1,
                sequence_parallel=self._cfg.model.sequence_parallel,
                weight_init=self._cfg.get("value_head_init", "normal"),
                init_std=self._cfg.model.get("init_method_std", 0.02),
            )
        elif self.lm_head_chunk_size and post_process:
            from rlinf.hybrid_engines.megatron.output_projection import (
                install_chunked_projection,
            )

            install_chunked_projection(model)

        return model

    def optimizer_step(self, increment):
        success, grad_norm, num_zeros_in_grad = self.optimizer.step()

        self.lr_scheduler.step(increment=increment)

        lr = self.optimizer.param_groups[0]["lr"]

        return success, grad_norm, num_zeros_in_grad, lr

    def padding_to_max(self, chain_iterator):
        microbatches = list(chain_iterator)
        max_batch_seqlen = 0

        for batch in microbatches:
            current_seqlen = 0
            if isinstance(batch, dict):
                seqlens_in_batch = batch["attention_mask"].sum(
                    dim=-1, dtype=torch.int32
                )
                tp_size = parallel_state.get_tensor_model_parallel_world_size()
                cp_size = parallel_state.get_context_parallel_world_size()
                align_size = tp_size * cp_size * 2 if cp_size > 1 else tp_size
                pad_size = (align_size - seqlens_in_batch % align_size) % align_size
                seqlens_in_batch_padded = seqlens_in_batch + pad_size
                current_seqlen = seqlens_in_batch_padded.sum()
            elif isinstance(batch, list):
                item = batch[1]
                seqlens_in_batch = item.sum(dim=-1, dtype=torch.int32)
                tp_size = parallel_state.get_tensor_model_parallel_world_size()
                cp_size = parallel_state.get_context_parallel_world_size()
                align_size = tp_size * cp_size * 2 if cp_size > 1 else tp_size
                pad_size = (align_size - seqlens_in_batch % align_size) % align_size
                seqlens_in_batch_padded = seqlens_in_batch + pad_size
                current_seqlen = seqlens_in_batch_padded.sum()
            max_batch_seqlen = max(max_batch_seqlen, current_seqlen)

        for batch in microbatches:
            if isinstance(batch, dict):
                batch["max_batch_seqlen"] = max_batch_seqlen
            elif isinstance(batch, list):
                batch.append(max_batch_seqlen)

        return itertools.chain(microbatches)

    def make_data_iterator_list(
        self, data_iterator: Iterator, padding: bool = False, vpp_size: int = 1
    ) -> list[Iterator]:
        """
        Convert the data iterator into the format expected by Megatron.
        With interleaved pipeline parallelism, Megatron expects a
        list of one data iterator per model chunk.
        """
        if padding:
            data_iterator = self.padding_to_max(data_iterator)
        import copy

        if vpp_size > 1:
            batch_generator = batch_generator = [
                copy.deepcopy(data_iterator) for _ in range(vpp_size)
            ]  # number of vpp chunks
            batch_generator = [iter(b) for b in batch_generator]
        else:
            # no vpp
            batch_generator = iter(data_iterator)
        return batch_generator

    def _get_checkpoint_context(self):
        if self._cfg.megatron.non_persistent_ckpt_type == "local":
            try:
                from nvidia_resiliency_ext.checkpointing.local.ckpt_managers.local_manager import (  # type: ignore
                    LocalCheckpointManager,
                )
                from nvidia_resiliency_ext.checkpointing.local.replication.strategies import (  # type: ignore
                    CliqueReplicationStrategy,
                )
            except ModuleNotFoundError:
                raise RuntimeError(
                    "The 'nvidia_resiliency_ext' module is required for local "
                    "checkpointing but was not found. Please ensure it is installed."
                )

            if self._cfg.megatron.replication:
                repl_strategy = CliqueReplicationStrategy.from_replication_params(
                    self._cfg.megatron.replication_jump,
                    self._cfg.megatron.replication_factor,
                )
            else:
                repl_strategy = None

            checkpointing_context = {
                "local_checkpoint_manager": LocalCheckpointManager(
                    self._cfg.megatron.non_persistent_local_ckpt_dir,
                    repl_strategy=repl_strategy,
                )
            }
        else:
            checkpointing_context = {}
        return checkpointing_context

    @contextmanager
    def ensure_onloaded_and_then_offload(self):
        # Ensure weights and optimizer states are on GPU for checkpoint I/O;
        # checkpointing does not read or write gradients.
        if self.is_weight_offloaded:
            self.onload_model_weights_and_grad(load_grad=False)
        if self.is_optimizer_offloaded:
            self.onload_megatron_optimizer()

        yield

        # Now sft don't need to offload the weight, grad and optimizer
        if hasattr(self, "megatron_type") and self.megatron_type == "sft":
            return

        if self.offload_weight or self.offload_grad:
            self.offload_model_weights_and_grad(
                offload_grad=self.offload_grad,
                offload_weight=self.offload_weight,
            )
        if self.offload_optimizer:
            self.offload_megatron_optimizer()

    def save_checkpoint(
        self,
        save_path: str,
        step: int,
        num_floating_point_operations_so_far: int = 0,
    ) -> None:
        if not self.is_running:
            return

        with self.ensure_onloaded_and_then_offload():
            if self.mbridge:
                # save mbridge checkpoint to hf checkpoint
                hf_save_path = os.path.join(save_path, "hf_checkpoint")
                self.bridge.save_hf_pretrained(
                    self.model,
                    hf_save_path,
                    source_path=self._cfg.megatron.load,
                    show_progress=(torch.distributed.get_rank() == 0),
                    strict=True,
                )
            # for the next training, we also need to save the megatron checkpoint

            args = get_args()
            args.save = save_path
            save_checkpoint(
                iteration=step,
                model=self.model,
                optimizer=self.optimizer,
                opt_param_scheduler=self.lr_scheduler,
                num_floating_point_operations_so_far=num_floating_point_operations_so_far,
                checkpointing_context=self.checkpoint_context,
                preprocess_common_state_dict_fn=preprocess_common_state_dict,
            )

    def load_checkpoint(self, load_path):
        with self.ensure_onloaded_and_then_offload():
            args = get_args()
            args.load = load_path
            if self.mbridge:
                args.phase_transition_iterations = None
            # [torch>=2.6 defaults torch.load to weights_only=True
            original_torch_load = torch.load

            def trusted_torch_load(*load_args, **load_kwargs):
                load_kwargs.setdefault("weights_only", False)
                return original_torch_load(*load_args, **load_kwargs)

            torch.load = trusted_torch_load
            cpu_offload_enabled = bool(getattr(args, "optimizer_cpu_offload", False))
            try:
                with _patch_mcore_cpu_offload_checkpoint_load(cpu_offload_enabled):
                    load_checkpoint(
                        self.model,
                        self.optimizer,
                        self.lr_scheduler,
                        checkpointing_context=self.checkpoint_context,
                    )
                if (
                    self._cfg.lr_sched.get("override_opt_param_scheduler", False)
                    and self.optimizer is not None
                    and self.lr_scheduler is not None
                ):
                    sync_overridden_lr_scheduler_param_groups(
                        self.optimizer, self.lr_scheduler
                    )
            finally:
                torch.load = original_torch_load

    def load_state_dict(self, state_dict, strict=True):
        if len(self.model) == 1:
            self.model[0].load_state_dict(state_dict, strict=strict)
        else:
            for i in range(len(self.model)):
                parallel_state.set_virtual_pipeline_model_parallel_rank(i)
                self.model[i].load_state_dict(state_dict["model%d" % i], strict=strict)

    def get_model_module_list(self):
        def extract_module(model):
            if isinstance(model, (DDP, MCoreFloat16Module, Float16Module)):
                return extract_module(model.module)
            else:
                return model

        if isinstance(self.model, list):
            return list(map(extract_module, self.model))
        else:
            return [extract_module(self.model)]

    @staticmethod
    def _chunked_model_forward(
        model,
        *,
        input_ids,
        attention_mask,
        position_ids,
        packed_seq_params,
        label,
        label_mask,
        temperature,
        chunk_size,
        calculate_entropy,
        model_forward_kwargs,
    ):
        from rlinf.hybrid_engines.megatron.output_projection import chunked_scoring

        ddp_config = getattr(model, "ddp_config", None)
        need_dummy_grad = (
            bool(ddp_config.overlap_grad_reduce) if ddp_config is not None else True
        )
        with chunked_scoring(
            unwrap_model(model),
            labels=label,
            label_mask=label_mask,
            temperature=temperature,
            chunk_size=chunk_size,
            calculate_entropy=calculate_entropy,
            need_dummy_grad=need_dummy_grad,
        ) as captured:
            scores = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                packed_seq_params=packed_seq_params,
                **model_forward_kwargs,
            )
        output = {"log_probs": scores.squeeze(-1).contiguous()}
        if calculate_entropy:
            output["entropy"] = captured["entropy"].detach().contiguous()
        return output

    @staticmethod
    def custom_forward(
        model,
        input_ids,
        attention_mask,
        position_ids,
        sequence_parallel,
        value_model=False,
        pack_seqs=True,
        logits_processor=None,
        logits_processor_args: Optional[dict] = None,
        temperature: float = 1.0,
        max_batch_seqlen: int = 4096,
        padding_seqlen: Optional[int] = None,
        keep_left_padding: bool = False,
        packed_seq_params: Optional[PackedSeqParams] = None,
        mtp_labels: Optional[torch.Tensor] = None,
        mtp_loss_mask: Optional[torch.Tensor] = None,
        lm_head_chunk_size: int = 0,
        calculate_entropy: bool = False,
        **model_forward_kwargs,
    ):
        """Default forward pass for GPT models with optional sequence packing."""
        pre_process = unwrap_model(model).pre_process
        # Earlier pipeline stages return hidden states for the next stage.
        post_process = unwrap_model(model).post_process
        if packed_seq_params is not None:
            if post_process and mtp_labels is not None:
                model_forward_kwargs["labels"] = mtp_labels
                if mtp_loss_mask is not None:
                    model_forward_kwargs["loss_mask"] = mtp_loss_mask.float()
            if lm_head_chunk_size and post_process:
                if (
                    logits_processor_args is None
                    or "label" not in logits_processor_args
                    or "label_mask" not in logits_processor_args
                ):
                    raise ValueError(
                        "Chunked LM head requires label and label_mask in logits_processor_args"
                    )
                return MegatronModelManager._chunked_model_forward(
                    model,
                    input_ids=input_ids.contiguous(),
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    packed_seq_params=packed_seq_params,
                    label=logits_processor_args["label"],
                    label_mask=logits_processor_args["label_mask"],
                    temperature=temperature,
                    chunk_size=lm_head_chunk_size,
                    calculate_entropy=calculate_entropy,
                    model_forward_kwargs=model_forward_kwargs,
                )
            output = model(
                input_ids=input_ids.contiguous(),
                attention_mask=attention_mask,
                position_ids=position_ids,
                packed_seq_params=packed_seq_params,
                **model_forward_kwargs,
            )
            if post_process:
                output /= temperature
            if post_process and logits_processor is not None:
                return logits_processor(output, **logits_processor_args)
            return output
        if pack_seqs:
            batch_size, seq_len = attention_mask.shape[:2]
            if post_process and mtp_labels is not None:
                model_forward_kwargs["labels"] = preprocess_packed_seqs(
                    mtp_labels,
                    attention_mask,
                    pre_process=True,
                    padding_seqlen=padding_seqlen,
                )[0]
                if mtp_loss_mask is not None:
                    model_forward_kwargs["loss_mask"] = preprocess_packed_seqs(
                        mtp_loss_mask,
                        attention_mask,
                        pre_process=True,
                        padding_seqlen=padding_seqlen,
                    )[0].float()
            if model_packs_inputs(model):
                input_ids_rmpad, model_attention_mask, packed_seq_params = (
                    prepare_full_model_inputs(
                        input_ids, attention_mask, padding_seqlen=padding_seqlen
                    )
                )
                position_ids = None
            else:
                input_ids_rmpad, packed_seq_params = preprocess_packed_seqs(
                    input_ids,
                    attention_mask,
                    pre_process=pre_process,
                    padding_seqlen=padding_seqlen,
                )
                model_attention_mask = None
            input_ids_rmpad = input_ids_rmpad.contiguous()
            if lm_head_chunk_size and post_process:
                if (
                    logits_processor_args is None
                    or "label" not in logits_processor_args
                    or "label_mask" not in logits_processor_args
                ):
                    raise ValueError(
                        "Chunked LM head requires label and label_mask in logits_processor_args"
                    )
                packed_label = preprocess_packed_seqs(
                    logits_processor_args["label"],
                    attention_mask,
                    pre_process=True,
                    padding_seqlen=padding_seqlen,
                )[0]
                packed_label_mask = preprocess_packed_seqs(
                    logits_processor_args["label_mask"],
                    attention_mask,
                    pre_process=True,
                    padding_seqlen=padding_seqlen,
                )[0]
                output_dict = MegatronModelManager._chunked_model_forward(
                    model,
                    input_ids=input_ids_rmpad,
                    attention_mask=model_attention_mask,
                    position_ids=position_ids,
                    packed_seq_params=packed_seq_params,
                    label=packed_label,
                    label_mask=packed_label_mask,
                    temperature=temperature,
                    chunk_size=lm_head_chunk_size,
                    calculate_entropy=calculate_entropy,
                    model_forward_kwargs=model_forward_kwargs,
                )
                return {
                    k: postprocess_packed_seqs(
                        v,
                        packed_seq_params,
                        attention_mask,
                        batch_size,
                        seq_len,
                        post_process=post_process,
                    )
                    for k, v in output_dict.items()
                }
            output_orig = model(
                input_ids=input_ids_rmpad,
                attention_mask=model_attention_mask,
                position_ids=position_ids,
                packed_seq_params=packed_seq_params,
                **model_forward_kwargs,
            )
            if post_process:
                output_orig /= temperature
            if post_process and logits_processor is not None:
                args = {
                    k: preprocess_packed_seqs(
                        v,
                        attention_mask,
                        pre_process=True,
                        padding_seqlen=padding_seqlen,
                    )[0]
                    for k, v in logits_processor_args.items()
                }
                output_dict = logits_processor(output_orig, **args)
                output = {
                    k: postprocess_packed_seqs(
                        v,
                        packed_seq_params,
                        attention_mask,
                        batch_size,
                        seq_len,
                        post_process=post_process,
                    )
                    for k, v in output_dict.items()
                }
            else:
                output = postprocess_packed_seqs(
                    output_orig,
                    packed_seq_params,
                    attention_mask,
                    batch_size,
                    seq_len,
                    post_process=post_process,
                )
        else:
            if lm_head_chunk_size:
                raise ValueError("Chunked LM head requires pack_seqs=True")
            batch_size, sequence_length = attention_mask.shape
            # if keep_left_padding is True, we will handle new_input_ids of all pp stages
            new_input_ids, new_attention_mask, new_position_ids = remove_left_padding(
                input_ids,
                attention_mask,
                position_ids,
                sequence_parallel,
                pre_process=pre_process or keep_left_padding,
            )
            if post_process and mtp_labels is not None:
                model_forward_kwargs["labels"] = tensor_rm_left_padding(
                    mtp_labels, attention_mask, sequence_parallel
                )
                if mtp_loss_mask is not None:
                    model_forward_kwargs["loss_mask"] = tensor_rm_left_padding(
                        mtp_loss_mask, attention_mask, sequence_parallel
                    ).float()
            output_orig = model(
                input_ids=new_input_ids,
                attention_mask=new_attention_mask,
                position_ids=new_position_ids,
                **model_forward_kwargs,
            )
            if post_process:
                output_orig /= temperature
            if post_process and logits_processor is not None:
                args = {
                    k: tensor_rm_left_padding(v, attention_mask, sequence_parallel)
                    for k, v in (logits_processor_args or {}).items()
                }
                output_dict = logits_processor(output_orig, **args)
                output = {
                    k: recover_left_padding(
                        v,
                        new_attention_mask,
                        attention_mask,
                        sequence_length,
                        post_process=post_process,
                    )
                    if torch.is_tensor(v)
                    and v.ndim >= 2
                    and v.shape[:2] == new_attention_mask.shape
                    else v
                    for k, v in output_dict.items()
                }
            else:
                output = recover_left_padding(
                    output_orig,
                    new_attention_mask,
                    attention_mask,
                    sequence_length,
                    post_process=post_process,
                )

        if value_model and post_process:
            output = output[..., 0]
        return output

    def _get_pinned_buffer(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Get or create a pinned CPU buffer for the given tensor.
        Creates a pinned memory buffer on first call and caches it as `cpu_data` on `tensor`.
        Subsequent calls return the cached buffer for efficient DMA transfers.
        Args:
            tensor: The GPU tensor to create a pinned buffer for.
        Returns:
            A pinned CPU tensor with the same size, dtype, and layout as the input.
        """

        needed_size = tensor.untyped_storage().size()

        # check if there is a reusable buffer
        if hasattr(tensor, "cpu_data"):
            existing = getattr(tensor, "cpu_data")
            if (
                existing is not None
                and existing.untyped_storage().size() >= needed_size
            ):
                return existing

        # create new buffer (slightly larger to reuse)
        new_buffer = torch.empty(
            tensor.shape,
            dtype=tensor.dtype,
            pin_memory=True,
            device="cpu",
        )

        setattr(tensor, "cpu_data", new_buffer)
        return new_buffer

    def offload_model_weights_and_grad(self, offload_grad=True, offload_weight=True):
        if (not offload_grad or self.is_grad_offloaded) and (
            not offload_weight or self.is_weight_offloaded
        ):
            return

        for model_chunk in self.model:
            if isinstance(model_chunk, DDP):
                # All bf16 weights live in two flat _ParamAndGradBuffer groups,
                # model_chunk.buffers and model_chunk.expert_parallel_buffers.
                # Every parameter is a view into one of their param_data
                # tensors, so offloading those frees the whole model weight.
                param_grad_buffers = list(model_chunk.buffers) + list(
                    getattr(model_chunk, "expert_parallel_buffers", [])
                )
                for buffer in param_grad_buffers:
                    if (
                        offload_weight
                        and not self.is_weight_offloaded
                        and buffer.param_data.untyped_storage().size() > 0
                    ):
                        param_size = buffer.param_data.untyped_storage().size()
                        cpu_data = self._get_pinned_buffer(buffer.param_data)
                        cpu_data.copy_(buffer.param_data, non_blocking=True)
                        buffer.param_data_size = param_size
                        buffer.param_data.untyped_storage().resize_(0)
                        assert (
                            buffer.param_data_size == cpu_data.untyped_storage().size()
                        )

                    if (
                        offload_grad
                        and not self.is_grad_offloaded
                        and buffer.grad_data.untyped_storage().size() > 0
                    ):
                        # Gradients are discarded (recomputed after onload); only the
                        # storage is freed. Onload resizes back and zero-fills.
                        buffer.grad_data_size = (
                            buffer.grad_data.untyped_storage().size()
                        )
                        buffer.grad_data.untyped_storage().resize_(0)

            else:
                for param_name, param in model_chunk.named_parameters():
                    if (
                        offload_weight
                        and not self.is_weight_offloaded
                        and param.data is not None
                    ):
                        cpu_data = self._get_pinned_buffer(param.data)
                        cpu_data.copy_(param.data, non_blocking=True)

                    if (
                        offload_grad
                        and not self.is_grad_offloaded
                        and param.grad is not None
                    ):
                        cpu_data = self._get_pinned_buffer(param.grad)
                        cpu_data.copy_(param.grad, non_blocking=True)

        clear_memory()

        if offload_grad:
            self.is_grad_offloaded = True
        if offload_weight:
            self.is_weight_offloaded = True

    def onload_model_weights_and_grad(self, load_grad=True):
        if (not self.is_weight_offloaded) and (
            not (load_grad and self.is_grad_offloaded)
        ):
            return

        gc.collect()
        Worker.torch_platform.empty_cache()
        for model_chunk in self.model:
            if isinstance(model_chunk, DDP):
                # Restore the two flat param_data groups (dense + expert) freed in
                # offload. Symmetric to offload_model_weights_and_grad.
                param_grad_buffers = list(model_chunk.buffers) + list(
                    getattr(model_chunk, "expert_parallel_buffers", [])
                )
                for buffer in param_grad_buffers:
                    # sometimes, we don't want to load grad for pure inference
                    if load_grad and self.is_grad_offloaded:
                        if hasattr(buffer, "grad_data_size"):
                            buffer.grad_data.untyped_storage().resize_(
                                buffer.grad_data_size
                            )
                            buffer.grad_data.zero_()

                    if self.is_weight_offloaded:
                        if buffer.param_data.untyped_storage().size() == 0:
                            buffer.param_data.untyped_storage().resize_(
                                buffer.param_data_size
                            )
                            # copy data from cpu to cuda
                            buffer.param_data.copy_(
                                buffer.param_data.cpu_data, non_blocking=True
                            )

            else:
                device_id = Worker.torch_platform.current_device()
                for _, param in model_chunk.named_parameters():
                    if self.is_weight_offloaded:
                        param.data = param.data.to(device_id, non_blocking=True)
                    if load_grad and self.is_grad_offloaded:
                        if param.grad is not None:
                            param.grad = param.grad.to(device_id, non_blocking=True)
        clear_memory()

        self.is_weight_offloaded = False
        if load_grad:
            self.is_grad_offloaded = False

    def offload_megatron_copy_params(self, optimizers):
        """
        Offload optimizer parameters to CPU. Supports both Megatron optimizers
        and `ChainedOptimizer`, which wraps a list of underlying optimizers.

        Args:
            optimizers: The optimizer or ChainedOptimizer instance.
        """

        def _iter_opts(opt):
            if isinstance(opt, ChainedOptimizer):
                return opt.chained_optimizers
            return [opt]

        def offload_tensor_to_cpu(tensor):
            if tensor is None:
                return
            tensor.data = tensor.data.to("cpu", non_blocking=True)

        def offload_group_to_cpu(group):
            if group is None:
                return

            if isinstance(group, list):
                for param_group in group:
                    if isinstance(param_group, list):
                        for param in param_group:
                            offload_tensor_to_cpu(param)
                    else:
                        offload_tensor_to_cpu(param_group)
            else:
                offload_tensor_to_cpu(group)

        # Offload all parameter groups to CPU for each underlying optimizer

        for _opt in _iter_opts(optimizers):
            if hasattr(_opt, "shard_fp32_from_float16_groups"):
                offload_group_to_cpu(_opt.shard_fp32_from_float16_groups)

    def load_megatron_copy_params(self, optimizers):
        """
        Load optimizer parameters back to GPU. Handles ChainedOptimizer.

        Args:
            optimizers: Optimizer or ChainedOptimizer instance.
        """

        def _iter_opts(opt):
            if isinstance(opt, ChainedOptimizer):
                return opt.chained_optimizers
            return [opt]

        def load_tensor_to_gpu(tensor):
            if tensor is None:
                return
            device_id = Worker.torch_platform.current_device()
            tensor.data = tensor.data.to(device_id, non_blocking=True)

        def load_group_to_gpu(group):
            if group is None:
                return

            if isinstance(group, list):
                for param_group in group:
                    if isinstance(param_group, list):
                        for param in param_group:
                            load_tensor_to_gpu(param)
                    else:
                        load_tensor_to_gpu(param_group)
            else:
                load_tensor_to_gpu(group)

        # Load all parameter groups to GPU for each underlying optimizer

        for _opt in _iter_opts(optimizers):
            if hasattr(_opt, "shard_fp32_from_float16_groups"):
                load_group_to_gpu(_opt.shard_fp32_from_float16_groups)

    def optimizer_states_to_cycle(self, inner_optimizer):
        """Per-param state dicts that RLinf cycles between GPU and CPU.

        With mcore optimizer_cpu_offload, inner_optimizer is a
        HybridDeviceOptimizer that splits state by offload_fraction into
        gpu_optimizer (resident on GPU) and cpu_optimizers (resident on CPU).
        Only the gpu_optimizer portion needs cycling; the cpu_optimizers
        portion must stay on CPU.
        """
        is_hdo = inner_optimizer.__class__.__name__ == "HybridDeviceOptimizer"
        if not is_hdo:
            return list(inner_optimizer.state.values())
        gpu_opt = getattr(inner_optimizer, "gpu_optimizer", None)
        if gpu_opt is None:
            # offload_fraction == 1.0: all state is CPU-resident.
            return []
        return list(gpu_opt.state.values())

    def _ddp_param_storage_ids(self) -> set[int]:
        """Return untyped storage identities owned by DDP ``param_data`` buffers."""
        storage_ids: set[int] = set()
        for model_chunk in self.model or ():
            if not isinstance(model_chunk, DDP):
                continue
            param_grad_buffers = list(model_chunk.buffers) + list(
                getattr(model_chunk, "expert_parallel_buffers", [])
            )
            for buffer in param_grad_buffers:
                if buffer.param_data is not None:
                    storage_ids.add(buffer.param_data.untyped_storage()._cdata)
        return storage_ids

    def offload_megatron_optimizer(self):
        if self.is_optimizer_offloaded:
            return

        def iter_opts(opt):
            if isinstance(opt, ChainedOptimizer):
                return opt.chained_optimizers
            return [opt]

        ddp_param_storages = self._ddp_param_storage_ids()
        for opt in iter_opts(self.optimizer):
            self.offload_megatron_copy_params(opt)
            for v in self.optimizer_states_to_cycle(opt.optimizer):
                # Offloading through resetting the storage size can ensure that
                # the tensor can be offloaded correctly even when it has tensor
                # views. Mirrors the onload path: same three keys.
                for k in ("exp_avg", "exp_avg_sq", "master_param"):
                    if k not in v:
                        continue
                    t = v[k]
                    if (
                        k == "master_param"
                        and torch.is_tensor(t)
                        and t.untyped_storage()._cdata in ddp_param_storages
                    ):
                        # Native-fp32 master_param aliases DDP's buffer.param_data,
                        # which is already cycled by offload/onload_model_weights_and_grad.
                        continue
                    if torch.is_tensor(t) and t.is_cuda:
                        cpu_data = self._get_pinned_buffer(t)
                        cpu_data.copy_(t.data, non_blocking=True)
                        t.storage().resize_(0)
        clear_memory()

        self.is_optimizer_offloaded = True

    def onload_megatron_optimizer(self):
        if not self.is_optimizer_offloaded:
            return

        def iter_opts(opt):
            if isinstance(opt, ChainedOptimizer):
                return opt.chained_optimizers
            return [opt]

        ddp_param_storages = self._ddp_param_storage_ids()
        for opt in iter_opts(self.optimizer):
            self.load_megatron_copy_params(opt)
            for v in self.optimizer_states_to_cycle(opt.optimizer):
                # support resuming training w/o precision aware optimizer
                dev = Worker.torch_platform.current_device()
                for k in ("exp_avg", "exp_avg_sq", "master_param"):
                    if k not in v:
                        continue
                    t = v[k]
                    if (
                        k == "master_param"
                        and torch.is_tensor(t)
                        and t.untyped_storage()._cdata in ddp_param_storages
                    ):
                        continue
                    has_cd = hasattr(t, "cpu_data")
                    if has_cd:
                        t.data = t.cpu_data.to(dev, non_blocking=True)
                    elif not t.is_cuda:
                        t.data = t.to(dev)
        clear_memory()
        self.is_optimizer_offloaded = False

    def init_profiler(self):
        # here we should validate profiler's schedule info
        assert (
            self._cfg.megatron.profiler.schedule_warmup is not None
            and self._cfg.megatron.profiler.schedule_warmup >= 0
        ), "<schedule_warmup> must be set and greater than 0 when using profiler."
        assert (
            self._cfg.megatron.profiler.schedule_active is not None
            and self._cfg.megatron.profiler.schedule_active > 0
        ), "<schedule_active> must be set and greater than 0 when using profiler."

        self.profiler = PyTorchProfiler.from_config(self._cfg.megatron.profiler)

        self.forward_only_record = PyTorchProfilerFunc("forward_only")
        self.dynamic_batch_processing_record = PyTorchProfilerFunc(
            "dynamic_batch_processing"
        )
        self.static_batch_processing_record = PyTorchProfilerFunc(
            "static_batch_processing"
        )
        self.broadcast_outputs_record = PyTorchProfilerFunc("broadcast_outputs")
        self.megatron_forward_backward_record = PyTorchProfilerFunc(
            "megatron_forward_backward"
        )
