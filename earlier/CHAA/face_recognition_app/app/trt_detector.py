"""TensorRT YuNet inference and CUDA box decoding for Jetson."""
import numpy as np
import torch
import torch.nn.functional as F
import sys
sys.path.append('/usr/lib/python3.8/dist-packages')
import tensorrt as trt


class CudaYuNet:
    def __init__(self, path, threshold=0.75):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(path, 'rb') as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError('Could not load TensorRT YuNet engine')
        self.context = self.engine.create_execution_context()
        self.buffers = {}
        self.bindings = []
        for i in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = {trt.float32: torch.float32, trt.float16: torch.float16,
                     trt.int32: torch.int32, trt.int8: torch.int8,
                     trt.bool: torch.bool}[self.engine.get_binding_dtype(i)]
            value = torch.empty(shape, dtype=dtype, device='cuda')
            self.buffers[self.engine.get_binding_name(i)] = value
            self.bindings.append(value.data_ptr())
        self.threshold = threshold

    def detect(self, frame):
        h, w = frame.shape[:2]
        image = torch.as_tensor(frame, device='cuda').permute(2, 0, 1)[None].float()
        self.buffers['input'].copy_(F.interpolate(image, (640, 640), mode='bilinear', align_corners=False))
        stream = torch.cuda.current_stream()
        if not self.context.execute_async_v2(self.bindings, stream.cuda_stream):
            raise RuntimeError('TensorRT YuNet inference failed')
        boxes, scores = [], []
        for stride in (8, 16, 32):
            score = (self.buffers['cls_'+str(stride)].flatten().clamp(0, 1) *
                     self.buffers['obj_'+str(stride)].flatten().clamp(0, 1)).sqrt()
            ids = (score >= self.threshold).nonzero().flatten()
            b = self.buffers['bbox_'+str(stride)][0, ids]
            cx = (ids.remainder(640//stride) + b[:, 0]) * stride
            cy = (torch.div(ids, 640//stride, rounding_mode='floor') + b[:, 1]) * stride
            bw, bh = b[:, 2].exp()*stride, b[:, 3].exp()*stride
            box = torch.stack((cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2), dim=1)
            boxes.append(box); scores.append(score[ids])
        boxes, scores = torch.cat(boxes), torch.cat(scores)
        order = scores.argsort(descending=True)
        keep = []
        while order.numel():
            i = order[0]; keep.append(i)
            rest = order[1:]
            inter = (torch.minimum(boxes[i, 2:], boxes[rest, 2:]) -
                     torch.maximum(boxes[i, :2], boxes[rest, :2])).clamp(min=0).prod(dim=1)
            area = (boxes[:, 2:]-boxes[:, :2]).prod(dim=1)
            order = rest[inter / (area[i]+area[rest]-inter+1e-6) <= 0.3]
        if not keep:
            return []
        boxes = boxes[torch.stack(keep)]
        boxes[:, (0, 2)] *= w/640
        boxes[:, (1, 3)] *= h/640
        boxes[:, (0, 2)] = boxes[:, (0, 2)].clamp(0, w)
        boxes[:, (1, 3)] = boxes[:, (1, 3)].clamp(0, h)
        return [(int(x0), int(y0), int(x1-x0), int(y1-y0))
                for x0,y0,x1,y1 in boxes.cpu().tolist()
                if x1-x0 >= 24 and y1-y0 >= 24]
