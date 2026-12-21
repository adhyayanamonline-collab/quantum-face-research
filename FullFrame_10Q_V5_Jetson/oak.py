import time

class Oak:
    def __init__(self):
        import depthai as dai
        print("DepthAI",dai.__version__,flush=True)
        pipeline=dai.Pipeline()
        if int(dai.__version__.split('.')[0])>=3:
            cam=pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
            stream=cam.requestOutput((640,480),type=dai.ImgFrame.Type.BGR888p,fps=30)
            self.queue=stream.createOutputQueue(maxSize=1,blocking=False)
            pipeline.start()
            self.pipeline=pipeline
            self.device=pipeline.getDefaultDevice()
        else:
            cam=pipeline.create(dai.node.ColorCamera)
            cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
            cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
            cam.setPreviewSize(640,480)
            cam.setInterleaved(False)
            cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
            cam.setFps(30)
            out=pipeline.create(dai.node.XLinkOut)
            out.setStreamName("rgb")
            cam.preview.link(out.input)
            self.pipeline=None
            self.device=dai.Device(pipeline)
            self.queue=self.device.getOutputQueue("rgb",maxSize=1,blocking=False)

    def getBackendName(self):
        return "OAK RGB "+str(self.device.getUsbSpeed())

    def read(self):
        deadline=time.monotonic()+12
        while time.monotonic()<deadline:
            frame=self.queue.tryGet()
            if frame is not None:
                return True,frame.getCvFrame()
            time.sleep(.002)
        raise RuntimeError("OAK RGB timed out")

    def release(self):
        if self.pipeline is not None:
            self.pipeline.stop()
        else:
            self.device.close()
