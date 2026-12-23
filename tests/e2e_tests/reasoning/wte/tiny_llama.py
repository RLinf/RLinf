# Copyright 2026 The RLinf Authors.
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

"""Local synthetic checkpoint and exact receiver-side tensor oracle."""

import socket

import torch

VOCAB = 256
HIDDEN = 128
INTER = 256
LAYER = "model.layers.0."
TOKENS = (9, 177, 21)


def checkpoint(version):
    # Each update moves the argmax across the TP vocab partition boundary.
    embedding = torch.zeros(VOCAB, HIDDEN, dtype=torch.bfloat16)
    embedding[:, 0] = 1
    head = torch.zeros_like(embedding)
    # Keep the first distribution broad enough to distinguish policy scores.
    head[TOKENS[version], 0] = 0.5 if version == 0 else 2 + version
    norm = torch.full((HIDDEN,), float(version + 1), dtype=torch.float32)
    q = torch.arange(HIDDEN, dtype=torch.bfloat16).expand(HIDDEN, -1).T
    return {
        "model.embed_tokens.weight": embedding,
        LAYER + "self_attn.q_proj.weight": q * (version + 1),
        LAYER + "self_attn.k_proj.weight": torch.full(
            (HIDDEN, HIDDEN), version + 2, dtype=torch.bfloat16
        ),
        LAYER + "self_attn.v_proj.weight": torch.zeros(
            HIDDEN, HIDDEN, dtype=torch.bfloat16
        ),
        LAYER + "self_attn.o_proj.weight": torch.zeros(
            HIDDEN, HIDDEN, dtype=torch.bfloat16
        ),
        LAYER + "mlp.gate_proj.weight": torch.full(
            (INTER, HIDDEN), version + 3, dtype=torch.bfloat16
        ),
        LAYER + "mlp.up_proj.weight": torch.full(
            (INTER, HIDDEN), version + 4, dtype=torch.bfloat16
        ),
        LAYER + "mlp.down_proj.weight": torch.zeros(
            HIDDEN, INTER, dtype=torch.bfloat16
        ),
        LAYER + "input_layernorm.weight": norm.clone(),
        LAYER + "post_attention_layernorm.weight": norm.clone(),
        "model.norm.weight": norm.clone(),
        "lm_head.weight": head,
    }


def make_model(path):
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, PreTrainedTokenizerFast

    path.mkdir(parents=True, exist_ok=True)
    cfg = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    cfg.architectures = ["LlamaForCausalLM"]
    cfg.save_pretrained(path)
    # A checkpoint's default truncation must not alter the training policy.
    (path / "generation_config.json").write_text('{"do_sample": true, "top_k": 1}')
    tokens = ["<unk>", "<s>", "</s>"] + [f"t{i}" for i in range(3, VOCAB)]
    tk = Tokenizer(models.WordLevel(dict(zip(tokens, range(VOCAB))), unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    ).save_pretrained(path)
    save_file(
        {k: v.contiguous() for k, v in checkpoint(0).items()},
        str(path / "model.safetensors"),
        metadata={"format": "pt"},
    )


class WeightProbe:
    def trained_head_weight(self):
        # The rewarded token has a zero row in the initial checkpoint.
        return self.model_runner.get_model().lm_head.weight[TOKENS[1], 0].item()

    def verify_wte_shards(self, version):
        import vllm
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        rank = get_tensor_model_parallel_rank()
        world = get_tensor_model_parallel_world_size()
        weights = checkpoint(int(version))
        model = self.model_runner.get_model()
        expected = {}
        for target, source in (
            ("model.embed_tokens", "model.embed_tokens"),
            ("lm_head", "lm_head"),
        ):
            module = model.get_submodule(target)
            bounds = module.shard_indices
            expected[target + ".weight"] = weights[source + ".weight"][
                bounds.org_vocab_start_index : bounds.org_vocab_end_index
            ]

        def shard(suffix, dim):
            return weights[LAYER + suffix + ".weight"].chunk(world, dim=dim)[rank]

        expected[LAYER + "self_attn.qkv_proj.weight"] = torch.cat(
            [shard("self_attn." + n + "_proj", 0) for n in ("q", "k", "v")]
        )
        expected[LAYER + "mlp.gate_up_proj.weight"] = torch.cat(
            [shard("mlp." + n + "_proj", 0) for n in ("gate", "up")]
        )
        for n in ("self_attn.o_proj", "mlp.down_proj"):
            expected[LAYER + n + ".weight"] = shard(n, 1)
        for n in (
            "model.norm.weight",
            LAYER + "input_layernorm.weight",
            LAYER + "post_attention_layernorm.weight",
        ):
            expected[n] = weights[n]
        parameters = dict(model.named_parameters())
        assert set(parameters) == set(expected), set(parameters) ^ set(expected)
        for name, oracle in expected.items():
            value = parameters[name].detach().cpu()
            torch.testing.assert_close(
                value,
                oracle.to(torch.bfloat16),
                rtol=0,
                atol=0,
                msg=lambda s: f"{name}: {s}",
            )
        return {
            "host": socket.gethostname(),
            "tp_rank": rank,
            "tp_size": world,
            "gpu_uuid": str(
                torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
            ),
            "parameters_matched": len(expected),
            "version": version,
            "vllm": vllm.__version__,
        }
