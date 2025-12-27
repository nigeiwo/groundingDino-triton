import sys
import json
import io
import os
import cv2
import numpy as np
from transformers import AutoTokenizer
import triton_python_backend_utils as pb_utils
import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    stream=sys.stdout,
    force=True)
log = logging.getLogger(__name__)

class TritonPythonModel:
    """Your Python model must use the same class name. Every Python model
    that is created must have "TritonPythonModel" as the class name.
    """

    def initialize(self, args):
        """`initialize` is called only once when the model is being loaded.
        Implementing `initialize` function is optional. This function allows
        the model to intialize any state associated with this model.
        Parameters
        ----------
        args : dict
          Both keys and values are strings. The dictionary keys and values are:
          * model_config: A JSON string containing the model configuration
          * model_instance_kind: A string containing model instance kind
          * model_instance_device_id: A string containing model instance device ID
          * model_repository: Model repository path
          * model_version: Model version
          * model_name: Model name
        """

        # You must parse model_config. JSON string is not parsed here
        self.model_config = model_config = json.loads(args['model_config'])

        # Get OUTPUT_PIC configuration
        output_pic_config = pb_utils.get_output_config_by_name(
            model_config, "OUTPUT_PIC")

        # Convert Triton types to numpy types
        self.output_pic_dtype = pb_utils.triton_string_to_numpy(
            output_pic_config['data_type'])
        
        # Get IMG_SZ_SCALE_FACTOR configuration
        img_sz_scale_factor_config = pb_utils.get_output_config_by_name(
            model_config, "IMG_SZ_SCALE_FACTOR")

        # Convert Triton types to numpy types
        self.img_sz_scale_factor_dtype = pb_utils.triton_string_to_numpy(
            img_sz_scale_factor_config['data_type'])

        # Get OUTPUT_INPUT_IDS configuration
        output_input_ids_config = pb_utils.get_output_config_by_name(
            model_config, "OUTPUT_INPUT_IDS")

        # Convert Triton types to numpy types
        self.output_input_ids_dtype = pb_utils.triton_string_to_numpy(
            output_input_ids_config['data_type'])
        
         # Get OUTPUT_INPUT_IDS configuration
        output_atten_mask_config = pb_utils.get_output_config_by_name(
            model_config, "OUTPUT_ATTEN_MASK")

        # Convert Triton types to numpy types
        self.output_atten_mask_dtype = pb_utils.triton_string_to_numpy(
            output_atten_mask_config['data_type'])
        
        # Get OUTPUT_INPUT_IDS configuration
        output_pos_ids_config = pb_utils.get_output_config_by_name(
            model_config, "OUTPUT_POS_IDS")

        # Convert Triton types to numpy types
        self.output_pos_ids_dtype = pb_utils.triton_string_to_numpy(
            output_pos_ids_config['data_type'])
        
        # Get OUTPUT_TYPE_TOKEN_IDS configuration
        output_type_token_ids_config = pb_utils.get_output_config_by_name(
            model_config, "OUTPUT_TYPE_TOKEN_IDS")

        # Convert Triton types to numpy types
        self.output_type_token_ids_dtype = pb_utils.triton_string_to_numpy(
            output_type_token_ids_config['data_type'])

        # Get OUTPUT_TYPE_TOKEN_IDS configuration
        output_text_self_atten_mask_config = pb_utils.get_output_config_by_name(
            model_config, "OUTPUT_TEXT_SELF_ATTEN_MASK")

        # Convert Triton types to numpy types
        self.output_text_self_atten_mask_dtype = pb_utils.triton_string_to_numpy(
            output_text_self_atten_mask_config['data_type'])

    def execute(self, requests):
        """`execute` MUST be implemented in every Python model. `execute`
        function receives a list of pb_utils.InferenceRequest as the only
        argument. This function is called when an inference request is made
        for this model. Depending on the batching configuration (e.g. Dynamic
        Batching) used, `requests` may contain multiple requests. Every
        Python model, must create one pb_utils.InferenceResponse for every
        pb_utils.InferenceRequest in `requests`. If there is an error, you can
        set the error argument when creating a pb_utils.InferenceResponse
        Parameters
        ----------
        requests : list
          A list of pb_utils.InferenceRequest
        Returns
        -------
        list
          A list of pb_utils.InferenceResponse. The length of this list must
          be the same as `requests`
        """
        
        responses = []

        # Every Python backend must iterate over everyone of the requests
        # and create a pb_utils.InferenceResponse for each of them.
        for request in requests:
            # Get Pic
            in_pic = pb_utils.get_input_tensor_by_name(request, "INPUT_PIC")

            in_pic = in_pic.as_numpy()
            log.info(f"in_pic.shape  {in_pic.shape}\n")
            img_out, sz_scale_factor = self.preproc(in_pic)

            out_tensor_pic = pb_utils.Tensor("OUTPUT_PIC",
                                           img_out.astype(self.output_pic_dtype))
            img_sz_scale_factor = pb_utils.Tensor("IMG_SZ_SCALE_FACTOR",
                                           np.array([sz_scale_factor], dtype=self.img_sz_scale_factor_dtype))
            
            in_prompt = pb_utils.get_input_tensor_by_name(request, "PROMPT").as_numpy()[0]
            in_prompt = in_prompt.decode("UTF-8")
            tokenizer, text_inputs = self.get_inputs_numpy(256, in_prompt)
            out_tensor_text_input_ids = pb_utils.Tensor("OUTPUT_INPUT_IDS",
                                                        text_inputs[0].astype(self.output_input_ids_dtype))
            out_tensor_atten_mask = pb_utils.Tensor("OUTPUT_ATTEN_MASK",
                                                    text_inputs[1].astype(self.output_atten_mask_dtype))
            out_tensor_pos_ids = pb_utils.Tensor("OUTPUT_POS_IDS",
                                                    text_inputs[2].astype(self.output_pos_ids_dtype))
            out_tensor_type_token_ids = pb_utils.Tensor("OUTPUT_TYPE_TOKEN_IDS",
                                                    text_inputs[3].astype(self.output_type_token_ids_dtype))
            out_tensor_text_self_atten_mask = pb_utils.Tensor("OUTPUT_TEXT_SELF_ATTEN_MASK",
                                                    text_inputs[4].astype(self.output_text_self_atten_mask_dtype))

            # Create InferenceResponse. You can set an error here in case
            # there was a problem with handling this inference request.
            # Below is an example of how you can set errors in inference
            # response:
            #
            # pb_utils.InferenceResponse(
            #    output_tensors=..., TritonError("An error occured"))
            inference_response = pb_utils.InferenceResponse(
                output_tensors=[out_tensor_pic, out_tensor_text_input_ids,
                                out_tensor_atten_mask, out_tensor_pos_ids,
                                out_tensor_type_token_ids, out_tensor_text_self_atten_mask, img_sz_scale_factor])
            log.info(f"all preprocess inputs---- {text_inputs} \n")
            responses.append(inference_response)

        # You should return a list of pb_utils.InferenceResponse. Length
        # of this list must match the length of `requests` list.
        return responses

    def finalize(self):
        """`finalize` is called only once when the model is being unloaded.
        Implementing `finalize` function is OPTIONAL. This function allows
        the model to perform any necessary clean ups before exit.
        """
        log.info('Cleaning up...')

    def imnormalize(self, img, mean, std, to_rgb=True):
        """Inplace normalize an image with mean and std.
    
        Args:
            img (ndarray): Image to be normalized.
            mean (ndarray): The mean to be used for normalize.
            std (ndarray): The std to be used for normalize.
            to_rgb (bool): Whether to convert to rgb.

        Returns:
            ndarray: The normalized image.
        """
        # cv2 inplace normalization does not accept uint8
        assert img.dtype != np.uint8
        mean = np.float64(mean.reshape(1, -1))
        stdinv = 1 / np.float64(std.reshape(1, -1))
        if to_rgb:
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB, img)  # inplace
        cv2.subtract(img, mean, img)  # inplace
        cv2.multiply(img, stdinv, img)  # inplace
        return img

    def preproc(self, img, mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], input_size=(800, 1200)):
        img_w = img.shape[1]
        img_h = img.shape[0]
        scale_factor = min(input_size[0]/img_h, input_size[1]/img_w)
        scale_w = int(img_w * float(scale_factor) )
        scale_h = int(img_h * float(scale_factor) )
        log.info(f"img.shape {img.shape}---------")
        resized_img = cv2.resize(img, (scale_w, scale_h), interpolation=cv2.INTER_LINEAR)
        log.info(f" {resized_img.shape} -------------------------resize shape")
        padded_img_c0 = np.ones((input_size[0], input_size[1], 1)) * 114
        padded_img_c1 = np.ones((input_size[0], input_size[1], 1)) * 0
        padded_img_c2 = np.ones((input_size[0], input_size[1], 1)) * 0
        padded_img    = cv2.merge([padded_img_c0, padded_img_c1, padded_img_c2])
        log.info(f" {padded_img.shape} -----------------------padded_img.shape")

        padded_img[:scale_h, :scale_w, :] = resized_img
        padded_img = padded_img.astype(np.float32)
        padded_img = self.imnormalize(padded_img, np.asarray(mean), np.asarray(std))

        input_image = np.transpose(padded_img, [2, 0, 1])  # hwc -> chw
        img_data = input_image[np.newaxis, :, :, :]
        img_data = np.ascontiguousarray(img_data)
        return img_data, scale_factor
    
    def generate_masks_with_special_tokens_and_transfer_map_numpy(self, tokenized, special_tokens_list, tokenizer):
        """Generate attention mask between each pair of special tokens
        Args:
            input_ids (torch.Tensor): input ids. Shape: [bs, num_token]
            special_tokens_mask (list): special tokens mask.
        Returns:
            torch.Tensor: attention mask between each special tokens.
        """
        input_ids = tokenized["input_ids"]
        log.info(f"input_ids -- {input_ids}\n")
        bs, num_token = input_ids.shape
        # special_tokens_mask: bs, num_token. 1 for special tokens. 0 for normal tokens
        special_tokens_mask = np.zeros((bs, num_token), dtype=bool)
        for special_token in special_tokens_list:
            log.info(f" {(input_ids == special_token)} (input_ids == special_token)")
            log.info(f"special_tokens_mask {special_tokens_mask}")
            special_tokens_mask |= (input_ids == special_token)

        log.info(f"special_tokens_mask all {special_tokens_mask}")

        # idxs: each row is a list of indices of special tokens
        idxs = np.nonzero(special_tokens_mask)

        # generate attention mask and positional ids
        attention_mask = (
            np.repeat(np.eye(num_token, dtype=bool)[np.newaxis, :], bs, axis=0)
        )
        
        position_ids = np.zeros((bs, num_token), dtype=np.int32)
        cate_to_token_mask_list = [[] for _ in range(bs)]
        previous_col = 0
        log.info(f"idxs {idxs}")
        for i in range(len(idxs[0])):
            # row, col = idxs[i]
            row, col = idxs[0][i], idxs[1][i]
            if (col == 0) or (col == num_token - 1):
                attention_mask[row, col, col] = True
                position_ids[row, col] = 0
            else:
                attention_mask[row, previous_col + 1 : col + 1, previous_col + 1 : col + 1] = True
                position_ids[row, previous_col + 1 : col + 1] = np.arange(
                    0, col - previous_col
                )
                c2t_maski = np.zeros((num_token))
                c2t_maski[previous_col + 1 : col] = True
                cate_to_token_mask_list[row].append(c2t_maski)
            previous_col = col
        log.info(f"atten_mask {attention_mask}")

        cate_to_token_mask_list = [
            np.stack(cate_to_token_mask_listi, axis=0)
            for cate_to_token_mask_listi in cate_to_token_mask_list
        ]
        log.info(f"cate to token  {cate_to_token_mask_list}")
        # # padding mask
        # padding_mask = tokenized['attention_mask']
        # attention_mask = attention_mask & padding_mask.unsqueeze(1).bool() & padding_mask.unsqueeze(2).bool()

        return attention_mask, position_ids, cate_to_token_mask_list

    def get_inputs_numpy(self, max_text_len, caption):
        #assert text_threshold is not None or token_spans is not None, "text_threshould and token_spans should not be None at the same time!"
        caption = caption.lower()
        caption = caption.strip()
        if not caption.endswith("."):
            caption = caption + "."
            
        captions = [caption]
        tokenizer = AutoTokenizer.from_pretrained('/home/my/my/gd_pth/GroundingDINO/weights/bert-base-uncased')
        # encoder texts
        log.info(f"captions {captions}")
        tokenized = tokenizer(captions, padding="longest", return_tensors="np")
        specical_tokens = tokenizer.convert_tokens_to_ids(["[CLS]", "[SEP]", ".", "?"])
        
        (
            text_self_attention_masks,
            position_ids,
            cate_to_token_mask_list,
        ) = self.generate_masks_with_special_tokens_and_transfer_map_numpy(
            tokenized, specical_tokens, tokenizer)

        if text_self_attention_masks.shape[1] > max_text_len:
            text_self_attention_masks = text_self_attention_masks[
                :, : max_text_len, : max_text_len]
            
            position_ids = position_ids[:, : max_text_len]
            tokenized["input_ids"] = tokenized["input_ids"][:, : max_text_len]
            tokenized["attention_mask"] = tokenized["attention_mask"][:, : max_text_len]
            tokenized["token_type_ids"] = tokenized["token_type_ids"][:, : max_text_len]

        inputs = [
            tokenized["input_ids"],
            # "attention_mask": tokenized["attention_mask"].cuda(),
            tokenized["attention_mask"],
            # torch.tensor([[True, True, True, True, True, True, True, True, True, True, True, True]]).numpy(),
            position_ids,
            tokenized["token_type_ids"],
            text_self_attention_masks
            ]
        log.info(f' tokenized[input_ids] {tokenized["input_ids"]}')
        log.info(f'atten mask {tokenized["attention_mask"]}')
        log.info(f"pos id {position_ids}")
        log.info(f'token_typeid {tokenized["token_type_ids"]}')
        log.info(f"text_self_attention_masks {text_self_attention_masks}")
        return tokenizer, inputs