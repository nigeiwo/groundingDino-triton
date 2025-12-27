import sys
import json
import io
import os
import cv2
import numpy as np
from transformers import AutoTokenizer
import triton_python_backend_utils as pb_utils
import logging, sys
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
        log.info(f"----------------------------------------- {model_config}\n")
        
        # Get OUTPUT_LABELS configuration
        output_labels_config = pb_utils.get_output_config_by_name(
            model_config, "OUTPUT_LABELS")

        # Convert Triton types to numpy types
        self.output_labels_dtype = pb_utils.triton_string_to_numpy(
            output_labels_config['data_type'])

        # Get OUTPUT_RES_BBOX configuration
        output_res_bbox_config = pb_utils.get_output_config_by_name(
            model_config, "OUTPUT_RES_BBOX")

        # Convert Triton types to numpy types
        self.output_res_bbox_dtype = pb_utils.triton_string_to_numpy(
            output_res_bbox_config['data_type'])
        
        # # Get IMG_SZ_SCALE_FACTOR configuration
        # img_sz_scale_factor_config = pb_utils.get_output_config_by_name(
        #     model_config, "IMG_SZ_SCALE_FACTOR")

        # # Convert Triton types to numpy types
        # self.img_sz_scale_factor_dtype = pb_utils.triton_string_to_numpy(
        #     img_sz_scale_factor_config['data_type'])
        
        self.tokenizer = AutoTokenizer.from_pretrained('/home/my/my/gd_pth/GroundingDINO/weights/bert-base-uncased')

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
            # log.info(f"in_prompt = in_prompt.as_numpy()[0] {pb_utils.get_input_tensor_by_name(request, "PROMPT").as_numpy()}\n")
            in_logits = pb_utils.get_input_tensor_by_name(request, "INPUT_LOGITS")
            log.info(f"in_logits---- {in_logits}\n")
            in_logits = in_logits.as_numpy()[0]
            
            in_bbox = pb_utils.get_input_tensor_by_name(request, "INPUT_BBOX")
            in_bbox = in_bbox.as_numpy()[0]
            
            in_prompt = pb_utils.get_input_tensor_by_name(request, "PROMPT")
            log.info(f"in_prompt.as_numpy() {in_prompt.as_numpy()}")
            in_prompt = in_prompt.as_numpy()

            
            # img_sz_scale_factor = pb_utils.get_input_tensor_by_name(request, "IMG_SZ_SCALE_FACTOR")
            # img_sz_scale_factor = img_sz_scale_factor.as_numpy()[0]
            
            boxes_filt, pred_phrases = self.outputs_postprocess_numpy(in_prompt[0], self.tokenizer, in_logits, in_bbox)
            log.info(f"box_filt pred_phrase======== {boxes_filt, pred_phrases}\n")
            out_tensor_boxes= pb_utils.Tensor("OUTPUT_RES_BBOX",
                                           boxes_filt.astype(dtype=self.output_res_bbox_dtype))
            out_tensor_labels = pb_utils.Tensor("OUTPUT_LABELS",
                                           pred_phrases.astype(dtype=self.output_labels_dtype))
            # out_img_sz_scale_factor = pb_utils.Tensor("IMG_SZ_SCALE_FACTOR",
            #                                pred_phrases.astype(dtype=self.img_sz_scale_factor_dtype))

            # Create InferenceResponse. You can set an error here in case
            # there was a problem with handling this inference request.
            # Below is an example of how you can set errors in inference
            # response:
            #
            # pb_utils.InferenceResponse(
            #    output_tensors=..., TritonError("An error occured"))
            inference_response = pb_utils.InferenceResponse(
                output_tensors=[out_tensor_labels, out_tensor_boxes])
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

    def get_phrases_from_posmap_numpy(
        self, posmap, tokenized, tokenizer, left_idx: int = 0, right_idx: int = 255
    ):
        log.info(f"posmap {posmap}\n")
        if posmap.ndim == 1:
            posmap[0: left_idx + 1] = False
            posmap[right_idx:] = False
            non_zero_idx = posmap.nonzero()[0].tolist()
            log.info(f"non zero idx {non_zero_idx}\n")
            token_ids = [tokenized["input_ids"][i] for i in non_zero_idx]
            return tokenizer.decode(token_ids)
        else:
            raise NotImplementedError("posmap must be 1-dim")

    def sig(self, x):
        return 1/(1 + np.exp(-x))
    
    def outputs_postprocess_numpy(self, prompt, tokenizer, prediction_logits_, prediction_boxes_,
                                   box_threshold=0.5, text_threshold=0.3, with_logits=True, token_spans=None):
        log.info(f"prediction_logits_ shape bf squeeze {prediction_logits_.shape} \n")
        # prediction_logits_ = np.squeeze(prediction_logits_, 0) # prediction_logits.shape = (nq, 256)
        
        # prediction_boxes_ = np.squeeze(prediction_boxes_, 0) #[0]  # prediction_boxes.shape = (nq, 4)
        
        if prediction_logits_.ndim == 3 and prediction_logits_.shape[0] == 1:
            prediction_logits_ = np.squeeze(prediction_logits_, 0)
        elif prediction_logits_.ndim != 2:
            raise ValueError(f"Expected 2-D or 3-D (batch=1) logits, got {prediction_logits_.shape}")
        
        if prediction_boxes_.ndim == 3 and prediction_boxes_.shape[0] == 1:
            prediction_boxes_ = np.squeeze(prediction_boxes_, 0)
        elif prediction_boxes_.ndim != 2:
            raise ValueError(f"Expected 2-D or 3-D (batch=1) boxes, got {prediction_boxes_.shape}")
        prediction_logits_ = self.sig(prediction_logits_)

        # filter output
        filt_mask = prediction_logits_.max(axis=1) > box_threshold
        log.info(f"filt_mask {filt_mask}\n")
        logits_filt = prediction_logits_[filt_mask]  # num_filt, 256
        log.info(f"logits_filt {logits_filt}  --- {logits_filt.shape}\n")
        boxes_filt = prediction_boxes_[filt_mask]  # num_filt, 4
        log.info(f"boxes_filt {boxes_filt}  --- {boxes_filt.shape} \n", )

        log.info(f'prompt------------ {prompt} \n')
        log.info(f'prompt------------ {prompt.decode("utf8")} \n')
        tokenized = tokenizer(prompt.decode("utf8"))
        
        # build pred
        pred_phrases = []
        for logit, box in zip(logits_filt, boxes_filt):
            pred_phrase = self.get_phrases_from_posmap_numpy(logit > text_threshold, tokenized,tokenizer)
            log.info(f'logit------------ {logit} \n')
            log.info(f'box------------ {box} \n')
            log.info(f'pred_phrase------------ {pred_phrase} \n')
            if with_logits:
                pred_phrases.append((pred_phrase + f"({str(logit.max().item())[:4]})").encode("utf8"))
            else:
                pred_phrases.append(pred_phrase.encode("utf8"))
        return np.array(boxes_filt), np.stack(np.array(pred_phrases, dtype=np.object0), axis=0)