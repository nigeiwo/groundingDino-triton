
import argparse
import queue
import time
from functools import partial

import cv2
import numpy as np
import os
import sys
sys.path.append('./')
sys.path.append('../')
sys.path.append('../../')

cuda_lib = "/home/my/my/gd_triton/gd_triton/cuda_dir/lib64"
need_set = cuda_lib not in os.environ.get("LD_LIBRARY_PATH", "")
if need_set and not os.environ.get("_VLM_REEXEC"):
    # 第一次进来，环境变量还没设
    os.environ["LD_LIBRARY_PATH"] = f"{cuda_lib}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    os.environ["_VLM_REEXEC"] = "1"        # 防止无限循环
    os.execv(sys.executable, [sys.executable] + sys.argv)

import tritonclient.grpc as grpcclient
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException
import tritonclient.utils.shared_memory as shm
import tritonclient.utils.cuda_shared_memory as cudashm
from tritonclient import utils

from utils.logger import get_logger, check_logger


def parse_args():    
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        required=False,
        default=False,
        help='Enable verbose output'
    )
    parser.add_argument(
        '-m', '--model-name',
        type=str,
        required=False,
        default='ensemble_grounding_dino',
        help='Name of model. Default is ensemble_grounding_dino.'
    )
    parser.add_argument(
        '-u', '--url',
        type=str,
        required=False,
        default='localhost:8007',
        help='Inference server URL. Default is localhost:8001.'
    )
    parser.add_argument(
        '-i', '--protocol',
        type=str,
        required=False,
        default='GRPC',
        help='Protocol (HTTP/gRPC) used to ' +
             'communicate with inference service. Default is HTTP.'
    )
    parser.add_argument(
        '--use-cudashm',
        action='store_true',
        default=False,
        help='Use cuda shared memory'
    )
    parser.add_argument(
        '--use-shm',
        action='store_true',
        default=False,
        help='Use shared memory'
    )
    parser.add_argument(
        '--streaming',
        action='store_true',
        default=False,
        help='Use Streaming inference API. ' +
             'The flag is only available with gRPC protocol.'
    )
    parser.add_argument(
        '--image-filename',
        type=str,
        nargs='?',
        default='/home/my/my/gd_triton/gd_triton/grounding_dino_triton_depoly/pic_demo',
        help='Image path'
    )
    parser.add_argument(
        '--out-res-path',
        type=str,
        nargs='?',
        default='/home/my/my/gd_triton/gd_triton/grounding_dino_triton_depoly/pic_demo_out',
        help='Vis res image'
    )
    parser.add_argument(
        '--prompt',
        type=str,
        default="cat . dog",
        help='Input prompt'
    )
    return parser.parse_args()


class SharedMemory(object):
    def __init__(self, use_shm: bool, use_cudashm: bool, triton_client, protocol, input_metadata, output_metadata, max_size, logger=None):
        """
        Use shared memory mechanism in triton client
        Args:
            use_shm: whether to use system shared memory
            use_cudashm: whether to use cuda shared memory
            triton_client: triton client
            protocol: Protocol (http/grpc) used to communicate with inference service.
            output_metadata: output metadata
            max_obj_num: maximum number of objects in output data
        """
        self.use_shm = use_shm
        self.use_cudashm = use_cudashm
        self.triton_client = triton_client
        self.protocol = protocol
        self.output_metadata = output_metadata
        self.input_metadata = input_metadata
        self.max_size = max_size
        assert self.use_shm != self.use_cudashm # cudashm and shm cannot be used at the same time.
        check_logger(logger)
        self.logger = logger

    def register_cudashm(self, name, byte_size, data=None):
        '''
        Create and register cuda shared memory.
        Args:
            name: (str) The unique name of the cuda shared memory region to be created.
            byte_size: (int) The size in bytes of the cuda shared memory region to be created.
            data: Data in the cuda shared memory region to be created.

        Returns: (c_void_p) The handle for the cuda shared memory region.
        '''
        shm_handle = cudashm.create_shared_memory_region(name, byte_size, 0)
        # Put input data values into shared memory
        if data is not None:
            cudashm.set_shared_memory_region(shm_handle, [data])
        # Register shared memory region for inputs with Triton Server
        self.triton_client.register_cuda_shared_memory(name,
                                                       cudashm.get_raw_handle(shm_handle),
                                                       0,
                                                       byte_size)
        return shm_handle

    def register_shm(self, key, name, byte_size):
        '''
        Create and register system shared memory.
        Args:
            key: (str) The unique key of the shared memory object.
            name: (str) The unique name of the system shared memory region to be created.
            byte_size: (int) The size in bytes of the system shared memory region to be created.
            data: Data in the system shared memory region to be created.

        Returns: (c_void_p) The handle for the system shared memory region.
        '''
        shm_handle = shm.create_shared_memory_region(name, key, byte_size)
        self.triton_client.register_system_shared_memory(name, key, byte_size)
        return shm_handle

    def set_shared_memory_region(self, shm_handle, data):
        if self.use_cudashm:
            cudashm.set_shared_memory_region(shm_handle, [data])
        elif self.use_shm:
            shm.set_shared_memory_region(shm_handle, [data])

    def register(self):
        '''
        Create and register all inputs and outputs to the shared memory.
        Args:
            batched_image_data: input data.

        Returns:
        '''
        shm_inputs_name = [f'input{i}_data' for i in range(len(self.input_metadata))]
        # shm size
        self.shm_ip_handles = []
        inputs_byte_size = []
        for i in range(len(self.input_metadata)):
            triton_dtype = self.input_metadata[i].datatype if self.protocol == 'grpc' \
                else self.input_metadata[i]['datatype']
            input_dtype = utils.triton_to_np_dtype(triton_dtype)
            if triton_dtype == 'BYTES':
                input_unit_byte_size = self.max_size
            else:
                input_unit_byte_size = np.ones(1, dtype=input_dtype).itemsize
            in_metadata_shape = self.input_metadata[i].shape if self.protocol == 'grpc' \
                else self.input_metadata[i]['shape']
            data_size = np.prod(
                [shape_value if shape_value > 0 else self.max_size for shape_value in in_metadata_shape])

            input_byte_size = input_unit_byte_size * data_size
            inputs_byte_size.append(input_byte_size)
            if self.use_cudashm:
                self.shm_op_handles.append(self.register_cudashm(shm_inputs_name[i], input_byte_size))
            elif self.use_shm:
                self.shm_op_handles.append(self.register_shm(f'/input{i}', shm_inputs_name[i], input_byte_size))

        shm_outputs_name = [f'output{i}_data' for i in range(len(self.output_metadata))]
        # shm size
        self.shm_op_handles = []
        outputs_byte_size = []
        for i in range(len(self.output_metadata)):
            triton_dtype = self.output_metadata[i].datatype if self.protocol == 'grpc' \
                else self.output_metadata[i]['datatype']
            output_dtype = utils.triton_to_np_dtype(triton_dtype)
            if triton_dtype == 'BYTES':
                output_unit_byte_size = self.max_size
            else:
                output_unit_byte_size = np.ones(1, dtype=output_dtype).itemsize
            out_metadata_shape = self.output_metadata[i].shape if self.protocol == 'grpc' \
                else self.output_metadata[i]['shape']
            data_size = np.prod(
                [shape_value if shape_value > 0 else self.max_size for shape_value in out_metadata_shape])

            output_byte_size = output_unit_byte_size * data_size
            outputs_byte_size.append(output_byte_size)
            if self.use_cudashm:
                self.shm_op_handles.append(self.register_cudashm(shm_outputs_name[i], output_byte_size))
            elif self.use_shm:
                self.shm_op_handles.append(self.register_shm(f'/output{i}', shm_outputs_name[i], output_byte_size))
        return shm_inputs_name, shm_outputs_name, inputs_byte_size, outputs_byte_size, \
               self.shm_ip_handle, self.shm_op_handles

    def set_shared_memory(self, data, name, byte_size):
        type_data = type(data)
        assert type_data == grpcclient.InferInput or type_data == httpclient.InferInput or \
               type_data == grpcclient.InferRequestedOutput or type_data == grpcclient.InferRequestedOutput
        data.set_shared_memory(name, byte_size)
        return data

    def get_outputs(self, result, output_names, shm_op_handles):
        # Read results from the shared memory.
        output_data = {}
        for i, output_name in enumerate(output_names):
            output = result.get_output(output_name)
            if output is not None:
                output_dtype = utils.triton_to_np_dtype(
                    output.datatype if self.protocol == "grpc" else output['datatype'])
                output_shape = output.shape if self.protocol == "grpc" else output['shape']
                if self.use_cudashm:
                    output_data[output_name] = cudashm.get_contents_as_numpy(
                        shm_op_handles[i], output_dtype, output_shape)
                elif self.use_shm:
                    output_data[output_name] = shm.get_contents_as_numpy(
                        shm_op_handles[i], output_dtype, output_shape)
            else:
                self.logger.error("OUTPUT0 is missing in the response.")
                sys.exit(1)
        return output_data

    def destroy(self):
        if self.use_cudashm:
            self.triton_client.unregister_cuda_shared_memory()
            assert len(cudashm.allocated_shared_memory_regions()) == 1 + len(self.shm_op_handles)
            cudashm.destroy_shared_memory_region(self.shm_ip_handle)
            for i in range(len(self.shm_op_handles)):
                cudashm.destroy_shared_memory_region(self.shm_op_handles[i])
            assert len(cudashm.allocated_shared_memory_regions()) == 0
        elif self.use_shm:
            self.triton_client.unregister_system_shared_memory()
            assert len(shm.mapped_shared_memory_regions()) == 1 + len(self.shm_op_handles)
            shm.destroy_shared_memory_region(self.shm_ip_handle)
            for i in range(len(self.shm_op_handles)):
                shm.destroy_shared_memory_region(self.shm_op_handles[i])
            assert len(shm.mapped_shared_memory_regions()) == 0

from time import perf_counter
import statistics as stat

class LatencyMeter:
    """统计单次延迟 + 吞吐的轻量计时器"""
    def __init__(self):
        self.clear()

    def clear(self):
        self.ticks = []          # 每次 infer 耗时（ms）
        self.batch_lat = []      # 每个 batch 总耗时（ms）

    def tick(self, t0: float) -> float:
        """记录一次推理耗时（ms）"""
        lat = (perf_counter() - t0) * 1000
        self.ticks.append(lat)
        return lat

    def batch_done(self, batch_size: int, t0: float) -> dict:
        """batch 结束，计算吞吐等指标"""
        batch_ms = (perf_counter() - t0) * 1000
        self.batch_lat.append(batch_ms)
        return dict(
            batch_size=batch_size,
            batch_time=batch_ms,
            qps=batch_size * 1000 / batch_ms,
            mean_lat=stat.mean(self.ticks),
            p50_lat=stat.median(self.ticks),
            p99_lat=stat.quantiles(self.ticks, n=100)[98] if len(self.ticks) > 10 else None
        )

class VLMClient(object):
    def __init__(self, model_name, url, protocol="gRPC", verbose=False, use_cudashm=False, use_shm=False,
                 streaming=False, logger=None):
        self.protocol = protocol.lower()
        self.use_cudashm = use_cudashm
        self.use_shm = use_shm
        self.streaming = streaming
        if self.streaming:
            assert not (self.use_shm or self.use_cudashm), 'Shared memory cannot be used when using streaming!'
        self.model_name = model_name
        self.url = url
        self.verbose = verbose
        self.max_size = 2000
        check_logger(logger)
        self.logger = logger
        self.triton_client = self.get_triton_client()
        self.model_config = self.get_model_config()
        self.model_metadata = self.get_model_metadata()
        self.input_metadata, self.output_metadata, self.batch_size = self.get_model_info()
        assert self.batch_size <= 1
        self.logger.info(f'protocol: {self.protocol}')
        self.logger.info(f'url: {self.url}')
        self.logger.info(f'model_name: {self.model_name}')
        self.logger.info(f'use_cudashm: {self.use_cudashm}')
        self.logger.info(f'use_shm: {self.use_shm}')
        self.logger.info(f'streaming: {self.streaming}')

        if self.use_cudashm or self.use_shm:
            # unregister_shared_memory
            self.triton_client.unregister_system_shared_memory()
            self.triton_client.unregister_cuda_shared_memory()
            self.ShMemory = SharedMemory(self.use_shm, self.use_cudashm, self.triton_client,
                                         self.protocol, self.output_metadata, self.max_size, logger=self.logger)
            self.shm_inputs_name, self.shm_outputs_name, self.inputs_byte_size, \
            self.outputs_byte_size, self.shm_ip_handles, self.shm_op_handles = self.ShMemory.register()

    def parse_model_grpc(self, model_metadata, model_config):
        """
        Check the configuration of a model to make sure it meets the
        requirements for an image classification network (as expected by
        this client)
        """
        # if len(model_metadata.inputs) != 1:
        #     raise Exception("expecting 1 input, got {}".format(
        #         len(model_metadata.inputs)))

        # if len(model_config.input) != 1:
        #     raise Exception(
        #         "expecting 1 input in model configuration, got {}".format(
        #             len(model_config.input)))

        input_metadata = model_metadata.inputs
        output_metadata = model_metadata.outputs

        return input_metadata, output_metadata, model_config.max_batch_size

    def parse_model_http(self, model_metadata, model_config):
        """
        Check the configuration of a model to make sure it meets the
        requirements for an image classification network (as expected by
        this client)
        """

        input_metadata = model_metadata['inputs']
        output_metadata = model_metadata['outputs']

        return (input_metadata, output_metadata,
                model_config['max_batch_size'])

    def get_triton_client(self):
        try:
            if self.protocol == "grpc":
                # Create gRPC client for communicating with the server
                triton_client = grpcclient.InferenceServerClient(
                    url=self.url, verbose=self.verbose)
            else:
                # Create HTTP client for communicating with the server
                triton_client = httpclient.InferenceServerClient(
                    url=self.url, verbose=self.verbose)
        except Exception as e:
            self.logger.error("client creation failed: " + str(e))
            sys.exit(1)
        try:
            triton_client.is_model_ready(self.model_name)
        except Exception as e:
            self.logger.error("Server model is not ready: " + str(e))
            sys.exit(1)
        return triton_client

    def get_model_metadata(self):
        try:
            model_metadata = self.triton_client.get_model_metadata(model_name=self.model_name)
        except InferenceServerException as e:
            self.logger.error("failed to retrieve the metadata: " + str(e))
            sys.exit(1)
        return model_metadata

    def get_model_config(self):
        try:
            model_config = self.triton_client.get_model_config(model_name=self.model_name)
        except InferenceServerException as e:
            self.logger.error("failed to retrieve the config: " + str(e))
            sys.exit(1)
        return model_config

    def get_model_info(self):
        if self.protocol == "grpc":
            input_metadata, output_metadata, batch_size = self.parse_model_grpc(
                self.model_metadata, self.model_config.config)
        else:
            input_metadata, output_metadata, batch_size = self.parse_model_http(
                self.model_metadata, self.model_config)
        return input_metadata, output_metadata, batch_size

    def execute(self, image, prompt):
        print(image.shape)
        repeated_image = image
        batched_image = np.stack(repeated_image, axis=0)
        print(batched_image.shape)
        batched_prompt = np.stack(np.array([prompt.encode("utf-8")],dtype=np.object_), axis=0)
        inputs_data = [batched_image, batched_prompt]

        if self.use_cudashm or self.use_shm:
            for i in len(inputs_data):
                self.ShMemory.set_shared_memory_region(self.shm_ip_handles[i], inputs_data[i])

        self.input_names = [
            input.name if self.protocol == "grpc" else input['name']
            for input in self.input_metadata
        ]
        
        inputs = []
        for i, input_name in enumerate(self.input_names):
            # set the input data
            if self.protocol == "grpc":
                # print(inputs_data[i], self.input_metadata[i], "-----")
                inputs.append(grpcclient.InferInput(input_name, inputs_data[i].shape, self.input_metadata[i].datatype))
            else:
                inputs.append(httpclient.InferInput(input_name, inputs_data[i].shape, self.input_metadata[i]["data_type"]))

        if self.use_cudashm or self.use_shm:
            for i in len(self.shm_inputs_name):
                self.ShMemory.set_shared_memory(inputs[i], self.shm_inputs_name[i], self.inputs_byte_size[i])
        else:
            # print(len(inputs))
            for i in range(len(inputs)):
                # print(inputs_data[i])
                inputs[i].set_data_from_numpy(inputs_data[i])

        self.output_names = [
            output.name if self.protocol == "grpc" else output['name']
            for output in self.output_metadata
        ]

        outputs = []
        for i, output_name in enumerate(self.output_names):
            if self.protocol == "grpc":
                outputs.append(
                    grpcclient.InferRequestedOutput(output_name))
            else:
                outputs.append(
                    httpclient.InferRequestedOutput(output_name))
            if self.use_cudashm or self.use_shm:
                outputs[i] = self.ShMemory.set_shared_memory(outputs[i], self.shm_outputs_name[i], self.outputs_byte_size[i])

        # Send request
        if self.streaming:
            result = self.triton_client.async_stream_infer(self.model_name, inputs, outputs=outputs)
        else:
            result = self.triton_client.infer(self.model_name, inputs, outputs=outputs)

        return result

    def destroy(self):
        if self.use_cudashm or self.use_shm:
            self.ShMemory.destroy()

    def get_output(self, result):
        if self.use_cudashm or self.use_shm:
            # Read results from the shared memory.
            output_data = self.ShMemory.get_outputs(result, self.output_names, self.shm_op_handles)
        else:
            print(self.output_names)
            print(result, "result ------")
            output_data = {}
            for out_name in self.output_names:
                print(out_name, result, "---------")
                output_data[out_name] = result.as_numpy(out_name)
            # output_data = {out_name: result.as_numpy(out_name) for out_name in self.output_names}
        return output_data


def callback(user_data, result, error):
    if error:
        user_data._completed_requests.put(error)
    else:
        user_data._completed_requests.put(result)


class UserData:

    def __init__(self):
        self._completed_requests = queue.Queue()

if __name__ == '__main__':
    logger = get_logger('vlm_model_client')
    args = parse_args()
    os.makedirs(args.out_res_path, exist_ok=True)

    ImageClient = VLMClient(
        args.model_name, args.url, args.protocol,
        args.verbose, args.use_cudashm, args.use_shm,
        args.streaming, logger=logger
    )

    # 1. 准备图片列表
    image_dir = args.image_filename
    if os.path.isdir(image_dir):
        filenames = sorted([
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if os.path.isfile(os.path.join(image_dir, f)) and
               f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ])
    else:
        filenames = [image_dir]

    # 2. 构造 batch（这里保持你原来的 4×5=20 张逻辑）
    num_repeat = 4
    batch_size = 5
    files_loop = (filenames * num_repeat) * batch_size
    batches = [files_loop[i:i + batch_size] for i in range(0, len(files_loop), batch_size)]

    # 3. 计时器
    meter = LatencyMeter()
    user_data = UserData()

    for batch_idx, batch_files in enumerate(batches, 1):
        images = [cv2.imread(f) for f in batch_files]
        if any(im is None for im in images):
            logger.error("some image read failed, skip batch")
            continue

        # ---------- batch 级计时 ----------
        t_batch = perf_counter()
        if args.streaming:
            ImageClient.triton_client.start_stream(partial(callback, user_data))

        responses = []
        for im in images:
            t_sample = perf_counter()
            result = ImageClient.execute(im, args.prompt)
            meter.tick(t_sample)                      # 记录单张延迟
            if not args.streaming:
                responses.append(result)

        # ---------- 收结果 + 画框 ----------
        for k, (file_path, im) in enumerate(zip(batch_files, images)):
            if args.streaming:
                result = user_data._completed_requests.get()
            else:
                result = responses[k]

            output_data = ImageClient.get_output(result)
            # 以下保持你原来的画框逻辑
            img_h, img_w = 800, 1200
            for idx, bbox in enumerate(output_data['output_res_box']):
                bbox = bbox * [img_w, img_h, img_w, img_h] / output_data['img_sz_scale_factor']
                bbox[:2] -= bbox[2:] / 2
                bbox[2:] += bbox[:2]
                cv2.rectangle(im, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (255, 122, 0), 2)
                cv2.putText(im, output_data['output_labels'][idx].decode("utf-8"),
                            (int(bbox[0]), int(bbox[1]) - 5), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 1)
            out_name = os.path.basename(file_path)
            cv2.imwrite(os.path.join(args.out_res_path, out_name), im)

        # ---------- 打印 batch 指标 ----------
        metrics = meter.batch_done(len(images), t_batch)
        logger.info("[batch %02d] %s", batch_idx,
                    ", ".join(f"{k}={v:.2f}" for k, v in metrics.items() if v is not None))

    ImageClient.destroy()
    # 整体汇总
    if meter.ticks:
        logger.info("Overall: mean=%.2f ms, p50=%.2f ms, p99=%.2f ms, total_samples=%d",
                    stat.mean(meter.ticks), stat.median(meter.ticks),
                    stat.quantiles(meter.ticks, n=100)[98] if len(meter.ticks) > 10 else 0,
                    len(meter.ticks))