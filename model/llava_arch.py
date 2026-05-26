#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from .multimodal_encoder.builder import build_vision_tower
from .multimodal_projector.builder import build_vision_projector

from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

from llava.mm_utils import get_anyres_image_grid_shape


class LlavaMetaModel:

    def __init__(self, config):
        super(LlavaMetaModel, self).__init__(config)

        if hasattr(config, "mm_vision_tower"):
            self.vision_tower = build_vision_tower(config, delay_load=True)
            self.mm_projector = build_vision_projector(config)

            if 'unpad' in getattr(config, 'mm_patch_merge_type', ''):
                self.image_newline = nn.Parameter(
                    torch.empty(config.hidden_size, dtype=self.dtype)
                )

    def get_vision_tower(self):
        vision_tower = getattr(self, 'vision_tower', None)
        if type(vision_tower) is list:
            vision_tower = vision_tower[0]
        return vision_tower

    def initialize_vision_modules(self, model_args, fsdp=None):
        vision_tower = model_args.vision_tower
        mm_vision_select_layer = model_args.mm_vision_select_layer
        mm_vision_select_feature = model_args.mm_vision_select_feature
        pretrain_mm_mlp_adapter = model_args.pretrain_mm_mlp_adapter
        mm_patch_merge_type = model_args.mm_patch_merge_type

        self.config.mm_vision_tower = vision_tower

        if self.get_vision_tower() is None:
            vision_tower = build_vision_tower(model_args)

            if fsdp is not None and len(fsdp) > 0:
                self.vision_tower = [vision_tower]
            else:
                self.vision_tower = vision_tower
        else:
            if fsdp is not None and len(fsdp) > 0:
                vision_tower = self.vision_tower[0]
            else:
                vision_tower = self.vision_tower
            vision_tower.load_model()

        self.config.use_mm_proj = True
        self.config.mm_projector_type = getattr(model_args, 'mm_projector_type', 'linear')
        self.config.mm_hidden_size = vision_tower.hidden_size
        self.config.mm_vision_select_layer = mm_vision_select_layer
        self.config.mm_vision_select_feature = mm_vision_select_feature
        self.config.mm_patch_merge_type = mm_patch_merge_type

        if getattr(self, 'mm_projector', None) is None:
            self.mm_projector = build_vision_projector(self.config)

            if 'unpad' in mm_patch_merge_type:
                embed_std = 1 / torch.sqrt(torch.tensor(self.config.hidden_size, dtype=self.dtype))
                self.image_newline = nn.Parameter(
                    torch.randn(self.config.hidden_size, dtype=self.dtype) * embed_std
                )
        else:
            # In case it is frozen by LoRA
            for p in self.mm_projector.parameters():
                p.requires_grad = True

        if pretrain_mm_mlp_adapter is not None:
            mm_projector_weights = torch.load(pretrain_mm_mlp_adapter, map_location='cpu')
            def get_w(weights, keyword):
                return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}

            self.mm_projector.load_state_dict(get_w(mm_projector_weights, 'mm_projector'))


def unpad_image(tensor, original_size):
    """
    Unpads a PyTorch tensor of a padded and resized image.

    Args:
    tensor (torch.Tensor): The image tensor, assumed to be in CxHxW format.
    original_size (tuple): The original size of PIL image (width, height).

    Returns:
    torch.Tensor: The unpadded image tensor.
    """
    original_width, original_height = original_size
    current_height, current_width = tensor.shape[1:]

    original_aspect_ratio = original_width / original_height
    current_aspect_ratio = current_width / current_height

    if original_aspect_ratio > current_aspect_ratio:
        scale_factor = current_width / original_width
        new_height = int(original_height * scale_factor)
        padding = (current_height - new_height) // 2
        unpadded_tensor = tensor[:, padding:current_height - padding, :]
    else:
        scale_factor = current_height / original_height
        new_width = int(original_width * scale_factor)
        padding = (current_width - new_width) // 2
        unpadded_tensor = tensor[:, :, padding:current_width - padding]

    return unpadded_tensor


class LlavaMetaForCausalLM(ABC):

    @abstractmethod
    def get_model(self):
        pass

    def get_vision_tower(self):
        return self.get_model().get_vision_tower()

    def encode_images(self, images):
        image_features = self.get_model().get_vision_tower()(images)
        image_features = self.get_model().mm_projector(image_features)
        return image_features

    def prepare_inputs_labels_for_multimodal(
        self, input_ids, position_ids, attention_mask, past_key_values, labels,
        images, image_sizes=None
    ):
        vision_tower = self.get_vision_tower()
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        if type(images) is list or images.ndim == 5:
            if type(images) is list:
                images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]
            concat_images = torch.cat([image for image in images], dim=0)
            image_features = self.encode_images(concat_images)
            split_sizes = [image.shape[0] for image in images]
            image_features = torch.split(image_features, split_sizes, dim=0)
            mm_patch_merge_type = getattr(self.config, 'mm_patch_merge_type', 'flat')
            image_aspect_ratio = getattr(self.config, 'image_aspect_ratio', 'square')
            if mm_patch_merge_type == 'flat':
                image_features = [x.flatten(0, 1) for x in image_features]
            elif mm_patch_merge_type.startswith('spatial'):
                new_image_features = []
                for image_idx, image_feature in enumerate(image_features):
                    if image_feature.shape[0] > 1:
                        base_image_feature = image_feature[0]
                        image_feature = image_feature[1:]
                        height = width = self.get_vision_tower().num_patches_per_side
                        assert height * width == base_image_feature.shape[0]
                        if image_aspect_ratio == 'anyres':
                            num_patch_width, num_patch_height = get_anyres_image_grid_shape(image_sizes[image_idx], self.config.image_grid_pinpoints, self.get_vision_tower().config.image_size)
                            image_feature = image_feature.view(num_patch_height, num_patch_width, height, width, -1)
                        else:
                            raise NotImplementedError
                        if 'unpad' in mm_patch_merge_type:
                            image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                            image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                            image_feature = unpad_image(image_feature, image_sizes[image_idx])
                            image_feature = torch.cat((
                                image_feature,
                                self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)
                            ), dim=-1)
                            image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                        else:
                            image_feature = image_feature.permute(0, 2, 1, 3, 4).contiguous()
                            image_feature = image_feature.flatten(0, 3)
                        image_feature = torch.cat((base_image_feature, image_feature), dim=0)
                    else:
                        image_feature = image_feature[0]
                        if 'unpad' in mm_patch_merge_type:
                            image_feature = torch.cat((
                                image_feature,
                                self.model.image_newline[None].to(image_feature.device)
                            ), dim=0)
                    new_image_features.append(image_feature)
                image_features = new_image_features
            else:
                raise ValueError(f"Unexpected mm_patch_merge_type: {self.config.mm_patch_merge_type}")
        else:
            image_features = self.encode_images(images)

        # TODO: image start / end is not implemented here to support pretraining.
        if getattr(self.config, 'tune_mm_mlp_adapter', False) and getattr(self.config, 'mm_use_im_start_end', False):
            raise NotImplementedError

        # Let's just add dummy tensors if they do not exist,
        # it is a headache to deal with None all the time.
        # But it is not ideal, and if you have a better idea,
        # please open an issue / submit a PR, thanks.
        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        # remove the padding using attention_mask -- FIXME
        _input_ids = input_ids
        input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        new_token_types = []  # False=text, True=image (expanded sequence 기준)
        new_group_ids = []  # 0=system(+BOS), 1=image, 2=query (prompt 내에서만; generated는 별도)
        cur_image_idx = 0
        for batch_idx, cur_input_ids in enumerate(input_ids):
            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
            if num_images == 0:
                cur_image_features = image_features[cur_image_idx]
                cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                new_token_types.append(torch.zeros((cur_input_embeds.shape[0],), dtype=torch.bool, device=cur_input_embeds.device))
                new_group_ids.append(torch.zeros((cur_input_embeds.shape[0],), dtype=torch.long, device=cur_input_embeds.device))
                cur_image_idx += 1
                continue

            image_token_indices = [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]]
            cur_input_ids_noim = []
            cur_labels = labels[batch_idx]
            cur_labels_noim = []
            for i in range(len(image_token_indices) - 1):
                cur_input_ids_noim.append(cur_input_ids[image_token_indices[i]+1:image_token_indices[i+1]])
                cur_labels_noim.append(cur_labels[image_token_indices[i]+1:image_token_indices[i+1]])
            split_sizes = [x.shape[0] for x in cur_labels_noim]
            cur_input_embeds = self.get_model().embed_tokens(torch.cat(cur_input_ids_noim))
            cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)
            cur_new_input_embeds = []
            cur_new_labels = []
            cur_new_token_types = []
            cur_new_group_ids = []

            for i in range(num_images + 1):
                cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                cur_new_labels.append(cur_labels_noim[i])
                cur_new_token_types.append(torch.zeros((cur_input_embeds_no_im[i].shape[0],), dtype=torch.bool, device=cur_input_embeds.device))
                # i==0: <image> 이전 텍스트(시스템 프롬프트 + BOS 포함)로 간주, i>=1: query(유저 질문 + assistant prefix 포함)
                grp = 0 if i == 0 else 2
                cur_new_group_ids.append(torch.full((cur_input_embeds_no_im[i].shape[0],), grp, dtype=torch.long, device=cur_input_embeds.device))
                if i < num_images:
                    cur_image_features = image_features[cur_image_idx]
                    cur_image_idx += 1
                    cur_new_input_embeds.append(cur_image_features)
                    cur_new_labels.append(torch.full((cur_image_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))
                    cur_new_token_types.append(torch.ones((cur_image_features.shape[0],), dtype=torch.bool, device=cur_input_embeds.device))
                    cur_new_group_ids.append(torch.full((cur_image_features.shape[0],), 1, dtype=torch.long, device=cur_input_embeds.device))

            cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]

            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)
            cur_new_token_types = torch.cat(cur_new_token_types)
            cur_new_group_ids = torch.cat(cur_new_group_ids)

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)
            new_token_types.append(cur_new_token_types)
            new_group_ids.append(cur_new_group_ids)

        # Truncate sequences to max length as image embeddings can make the sequence longer
        tokenizer_model_max_length = getattr(self.config, 'tokenizer_model_max_length', None)
        if tokenizer_model_max_length is not None:
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]
            new_token_types = [x[:tokenizer_model_max_length] for x in new_token_types]
            new_group_ids = [x[:tokenizer_model_max_length] for x in new_group_ids]

        # Knockout 실험용 prompt token group 저장 (generated는 generation step에서 prompt_len 이후로 처리)
        ko_cfg = getattr(self, "_ko_cfg", None)
        ko_enabled = bool(isinstance(ko_cfg, dict) and ko_cfg.get("enabled"))
        if ko_enabled:
            # batch order 유지 (padding 전, 확장된 prompt 기준 index space)
            self._ko_prompt_group_ids = [x.detach().to("cpu") for x in new_group_ids]
            self._ko_prompt_len = [int(x.shape[0]) for x in new_group_ids]

        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)
        # Masks for vlm-interp style attention knockout / visualization.
        # These are in the expanded (multimodal) sequence index space *after padding*.
        image_tokens_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=new_labels[0].device)
        query_tokens_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=new_labels[0].device)

        amber_cfg = getattr(self, "_amber_mask_cfg", None)
        amber_enabled = bool(isinstance(amber_cfg, dict) and amber_cfg.get("enabled"))

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, 'tokenizer_padding_side', 'right') == "left":
                base = int(max_len - cur_len)
                new_input_embeds_padded.append(torch.cat((
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device),
                    cur_new_embed
                ), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
                    # token type masks
                    cur_tok_types = new_token_types[i].to(device=image_tokens_mask.device, dtype=torch.bool)
                    image_tokens_mask[i, base:base + cur_len] = cur_tok_types
                    query_tokens_mask[i, base:base + cur_len] = ~cur_tok_types
            else:
                base = 0
                new_input_embeds_padded.append(torch.cat((
                    cur_new_embed,
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)
                ), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
                    # token type masks
                    cur_tok_types = new_token_types[i].to(device=image_tokens_mask.device, dtype=torch.bool)
                    image_tokens_mask[i, base:base + cur_len] = cur_tok_types
                    query_tokens_mask[i, base:base + cur_len] = ~cur_tok_types

            # --- AMBER masking (expanded sequence index space) ---
            # generate_inference_data.py에서 self._amber_mask_cfg를 per-item으로 설정해 전달한다.
            # attention_mask는 transformers에서 key padding mask로 쓰이며, False 위치는 다른 토큰이 attend하지 못하게 된다.
            if amber_enabled and cur_len > 0:
                cur_token_type = new_token_types[i]  # shape: (cur_len,), bool (True=image)

                def _clamp_indices(idxs):
                    out = []
                    for x in idxs:
                        if not isinstance(x, int):
                            continue
                        if 0 <= x < int(cur_len):
                            out.append(x)
                    return out

                txt_sink = _clamp_indices(amber_cfg.get("txt_sink_indices", []))
                txt_sink_set = set(txt_sink)
                llm_img_sink = _clamp_indices(
                    amber_cfg.get("llm_img_sink_indices", amber_cfg.get("img_sink_indices", []))
                )
                llm_img_sink_set = set(llm_img_sink)

                # vit sink indices are within-image-feature indices; map them to expanded sequence indices
                vit_img_sink_within = amber_cfg.get("vit_img_sink_indices", [])

                # find contiguous image segments in expanded sequence
                img_positions = torch.where(cur_token_type)[0]
                vit_img_sink_expanded: list[int] = []
                if img_positions.numel() > 0 and vit_img_sink_within:
                    # split into segments (multiple images possible)
                    pos = img_positions.tolist()
                    segments = []
                    start = pos[0]
                    prev = pos[0]
                    for p in pos[1:]:
                        if p == prev + 1:
                            prev = p
                        else:
                            segments.append((start, prev + 1))  # [start, end)
                            start = p
                            prev = p
                    segments.append((start, prev + 1))

                    # AMBER eval uses one image per sample; use first segment
                    seg_start, seg_end = segments[0]
                    seg_len = int(seg_end - seg_start)
                    for v in vit_img_sink_within:
                        if not isinstance(v, int):
                            continue
                        if 0 <= v < seg_len:
                            vit_img_sink_expanded.append(seg_start + int(v))
                vit_img_sink_set = set(vit_img_sink_expanded)

                all_img_sink_set = llm_img_sink_set | vit_img_sink_set

                to_mask = set()
                if amber_cfg.get("mask_text_sink"):
                    to_mask.update(txt_sink)
                # backward compat: mask_img_sink -> llm img sink
                if amber_cfg.get("mask_img_sink") or amber_cfg.get("mask_llm_img_sink"):
                    to_mask.update(llm_img_sink_set)
                if amber_cfg.get("mask_vit_img_sink"):
                    to_mask.update(vit_img_sink_set)

                # non-sink matching sampling
                seed = int(amber_cfg.get("seed", 0))
                gen = torch.Generator(device="cpu")
                gen.manual_seed(seed)

                def _sample_nonsink(*, want_image: bool, k: int, banned: set):
                    if k <= 0:
                        return []
                    # exclude index 0 (보통 BOS) from random controls for stability
                    candidates = []
                    for idx in range(1, int(cur_len)):
                        if idx in banned or idx in to_mask:
                            continue
                        if bool(cur_token_type[idx].item()) != bool(want_image):
                            continue
                        candidates.append(idx)
                    if not candidates:
                        return []
                    if len(candidates) <= k:
                        return candidates
                    perm = torch.randperm(len(candidates), generator=gen)
                    pick = [candidates[int(j)] for j in perm[:k].tolist()]
                    return pick

                if amber_cfg.get("mask_text_nonsink_match"):
                    to_mask.update(_sample_nonsink(want_image=False, k=len(txt_sink), banned=txt_sink_set))

                # backward compat: mask_img_nonsink_match -> llm img sink match
                if amber_cfg.get("mask_img_nonsink_match") or amber_cfg.get("mask_llm_img_nonsink_match"):
                    to_mask.update(_sample_nonsink(want_image=True, k=len(llm_img_sink_set), banned=all_img_sink_set))

                if amber_cfg.get("mask_vit_img_nonsink_match"):
                    to_mask.update(_sample_nonsink(want_image=True, k=len(vit_img_sink_set), banned=all_img_sink_set))

                # apply mask in padded attention_mask
                for idx in to_mask:
                    if 0 <= idx < int(cur_len):
                        attention_mask[i, base + idx] = False

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None

        # Expose for vlm-interp knockout code path (passed via LlavaLlamaForCausalLM.generate()).
        # Store full (batch, seq) masks. For single-image inference we use batch=1.
        self._vlm_interp_image_tokens_mask = image_tokens_mask
        self._vlm_interp_query_tokens_mask = query_tokens_mask

        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels

    def initialize_vision_tokenizer(self, model_args, tokenizer):
        if model_args.mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

        if model_args.mm_use_im_start_end:
            num_new_tokens = tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

            if num_new_tokens > 0:
                input_embeddings = self.get_input_embeddings().weight.data
                output_embeddings = self.get_output_embeddings().weight.data

                input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True)
                output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True)

                input_embeddings[-num_new_tokens:] = input_embeddings_avg
                output_embeddings[-num_new_tokens:] = output_embeddings_avg

            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = True
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False

            if model_args.pretrain_mm_mlp_adapter:
                mm_projector_weights = torch.load(model_args.pretrain_mm_mlp_adapter, map_location='cpu')
                embed_tokens_weight = mm_projector_weights['model.embed_tokens.weight']
                assert num_new_tokens == 2
                if input_embeddings.shape == embed_tokens_weight.shape:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight[-num_new_tokens:]
                elif embed_tokens_weight.shape[0] == num_new_tokens:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight
                else:
                    raise ValueError(f"Unexpected embed_tokens_weight shape. Pretrained: {embed_tokens_weight.shape}. Current: {input_embeddings.shape}. Numer of new tokens: {num_new_tokens}.")
        elif model_args.mm_use_im_patch_token:
            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = False
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False
