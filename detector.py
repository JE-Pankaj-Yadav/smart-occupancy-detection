"""YOLO person detection with automatic CUDA selection and low-latency capture."""
from __future__ import annotations
import logging, os, threading, time
from typing import Optional
import cv2

LOG = logging.getLogger(__name__)

class OccupancyDetector:
    PERSON_CLASS_ID = 0
    def __init__(self, model_path="yolov8n.pt", confidence=.50):
        self.model_path=model_path; self.confidence=max(.01,min(1.,float(confidence)))
        self.device,self.device_name=self._select_device(); self._model=None; self._model_lock=threading.Lock()
    @staticmethod
    def _select_device():
        try:
            import torch
            if torch.cuda.is_available():
                name=torch.cuda.get_device_name(0); LOG.info("CUDA GPU detected: %s. YOLO will use GPU.",name); return "0",name
        except ImportError: LOG.warning("PyTorch unavailable; YOLO will use CPU.")
        except Exception as exc: LOG.warning("CUDA check failed (%s); YOLO will use CPU.",exc)
        LOG.info("CUDA GPU not available. YOLO will use CPU."); return "cpu","CPU"
    @property
    def acceleration_label(self): return "GPU" if self.device!="cpu" else "CPU"
    def runtime_info(self): return {"device":self.acceleration_label,"device_name":self.device_name}
    def set_confidence(self, confidence): self.confidence=max(.01,min(1.,float(confidence)))
    def load_model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    try:
                        from ultralytics import YOLO
                        self._model=YOLO(self.model_path)
                        LOG.info("Loaded %s on %s (%s).",self.model_path,self.acceleration_label,self.device_name)
                    except ImportError as exc: raise RuntimeError("Ultralytics is not installed. Run: pip install -r requirements.txt") from exc
                    except Exception as exc: raise RuntimeError(f"Could not load YOLO model '{self.model_path}': {exc}") from exc
        return self._model
    def process_frame(self, frame, threshold=4):
        if frame is None or frame.size==0: raise ValueError("Received an empty video frame")
        model=self.load_model()
        try: results=model.predict(source=frame,conf=self.confidence,device=self.device,verbose=False)
        except TypeError: results=model.predict(source=frame,conf=self.confidence,verbose=False)
        except Exception as exc: raise RuntimeError(f"YOLO inference failed on {self.acceleration_label}: {exc}") from exc
        result=results[0]; confs=[]
        for box in getattr(result,"boxes",None) or []:
            if int(box.cls[0].item())==self.PERSON_CLASS_ID: confs.append(float(box.conf[0].item()))
        count=len(confs); avg=sum(confs)/count if count else None; annotated=result.plot()
        color=(0,220,0) if count<=threshold else (0,0,235)
        cv2.putText(annotated,f"People: {count} / Max: {threshold}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,.9,color,2,cv2.LINE_AA)
        cv2.putText(annotated,f"Device: {self.acceleration_label}",(20,72),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
        return annotated,count,avg

class VideoProcessor:
    """One capture/inference thread; each browser receives only the freshest JPEG."""
    def __init__(self,detector,source=0,jpeg_quality=82,on_count=None,threshold=4):
        self.detector,self.source,self.jpeg_quality=detector,self._normalize_source(source),jpeg_quality
        self.on_count,self.threshold=on_count,max(1,int(threshold)); self.capture=None; self.thread:Optional[threading.Thread]=None
        self.stop_event=threading.Event(); self.lock=threading.Lock(); self.frame_ready=threading.Condition()
        self.latest_jpeg=None; self.latest_count=0; self.latest_confidence=None; self.running=False; self.error=None; self.last_frame_time=None; self.frame_sequence=0
    def set_threshold(self,threshold): self.threshold=max(1,int(threshold))
    def set_source(self,source): self.source=self._normalize_source(source)
    @staticmethod
    def _normalize_source(source):
        source=str(source).strip()
        if source.isdigit(): return int(source)
        if source.lower().startswith(("rtsp://","http://","https://")): return source
        return f"http://{source}/video" if "://" not in source else source
    def start(self):
        if self.running:return
        self.stop_event.clear()
        with self.lock:self.error=None
        self.running=True; self.thread=threading.Thread(target=self._run,name="video-processor",daemon=True); self.thread.start()
    def _open_source(self):
        cap=cv2.VideoCapture(self.source); cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        if not cap.isOpened(): cap.release(); raise RuntimeError(f"Unable to open video source: {self.source}")
        return cap
    def _run(self):
        try:
            self.capture=self._open_source()
            while not self.stop_event.is_set():
                ok,frame=self.capture.read()
                if not ok:
                    if isinstance(self.source,str) and os.path.isfile(self.source):self.capture.set(cv2.CAP_PROP_POS_FRAMES,0);continue
                    raise RuntimeError("Video source stopped or returned an invalid frame.")
                annotated,count,confidence=self.detector.process_frame(frame,self.threshold)
                ok,encoded=cv2.imencode(".jpg",annotated,[int(cv2.IMWRITE_JPEG_QUALITY),self.jpeg_quality]); raw_ok,raw=cv2.imencode(".jpg",frame,[int(cv2.IMWRITE_JPEG_QUALITY),90])
                if not ok:raise RuntimeError("Could not encode processed frame as JPEG.")
                with self.lock:self.latest_jpeg=encoded.tobytes();self.latest_count=count;self.latest_confidence=confidence;self.last_frame_time=time.time();self.frame_sequence+=1
                with self.frame_ready:self.frame_ready.notify_all()
                if self.on_count:self.on_count(count,snapshot_jpeg=raw.tobytes() if raw_ok else None)
        except Exception as exc:
            LOG.exception("Video processing stopped: %s",exc)
            with self.lock:self.error=str(exc)
        finally:
            if self.capture is not None:self.capture.release();self.capture=None
            self.running=False
            with self.frame_ready:self.frame_ready.notify_all()
    def stop(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive():self.thread.join(timeout=2)
        if self.capture is not None:self.capture.release();self.capture=None
        self.thread=None;self.running=False
    def get_snapshot(self):
        with self.lock:return self.latest_jpeg,self.latest_count,self.error,self.last_frame_time,self.latest_confidence
    def wait_for_frame(self,sequence,timeout=1):
        with self.frame_ready:self.frame_ready.wait_for(lambda:self.frame_sequence!=sequence or not self.running,timeout)
        with self.lock:return self.latest_jpeg,self.frame_sequence
