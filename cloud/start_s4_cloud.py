#!/usr/bin/env python3
"""Use original CloudTrack RPC, detector, pipeline and native wrappers, with explicit model paths."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
from frozen_prompt import SYSTEM, PROMPTS, prompt_hash, replace_original_prompt
MODELS={
 "llava13":("llava-1.5-13b-hf","f05ac8e73de4140edcd801eb4b235ab659ac47c0c79a8b7b3a47e4ba2eff2572","dcb26a3056525678ee1561e2f84ebbb01bd2b644d92be4a942cb9751a48ea55c",True),
 "llava7":("llava-1.5-7b-hf","0bde54495c54bcc346064a0d314b010d1c4d3ca7f7e583b6f711949a35352c0f","73af906b5ac12aea6eddf104d482d2a50bca30b20d61ee9f6c5269d3427a6991",True),
 "pali3":("paligemma-3b-mix-224","acdf1016c0f752846bd0f3b4289256352b8f81aa8e39f6270220cc6f2fb5c1a7","4c409fac461b069803703357d42cbd5eb822778ccc959af82da07b5899f1b6ef",False)}
def sha(p):
 return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
 if not ok: raise RuntimeError(str(msg))
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--model",choices=("llava13",),default="llava13")
 ap.add_argument("--prompt",choices=("P0",),default="P0")
 ap.add_argument("--cloud-root",type=Path,default=Path.home()/"workspace/CloudTrack")
 ap.add_argument("--model-root",type=Path,default=Path.home()/"models")
 ap.add_argument("--out",type=Path,default=Path.home()/"workspace/FASReTrack-Revision/experiments/s4_trigger_cloud_v1")
 ap.add_argument("--ip",default="0.0.0.0")
 ap.add_argument("--port",type=int,default=3000)
 ap.add_argument("--preflight",action="store_true")
 a=ap.parse_args(); root=a.cloud_root.resolve()
 name,h1,h2,quant=MODELS[a.model];path=(a.model_root/name).resolve()
 sources=json.loads((HERE/"cloud_source_hashes.json").read_text())
 for n,h in sources.items():
  require(sha(root/n)==h,f"Cloud source mismatch: {root/n}")
 require(sha(path/"config.json")==h1,"config hash differs from S3 P0")
 require(sha(path/"model.safetensors.index.json")==h2,"weight index hash differs from S3 P0")
 shards=sorted(set(json.loads((path/"model.safetensors.index.json").read_text())["weight_map"].values()))
 require(len(shards)==6 and all((path/n).is_file() and (path/n).stat().st_size>0 for n in shards),"weight shard missing")
 print("[CLOUD PREFLIGHT PASS]",a.model,path,a.prompt,prompt_hash(a.prompt),PROMPTS[a.prompt],flush=True)
 if a.preflight:return
 os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
 sys.path.insert(0,str(root));os.chdir(root)
 import torch,transformers,bitsandbytes,accelerate
 from cloud_track.foundation_model_wrappers.detector_vlm_pipeline import DetectorVlmPipeline,get_detector
 from cloud_track.foundation_model_wrappers.llava_wrapper import LlavaWrapper
 from cloud_track.foundation_model_wrappers.paligemma_wrapper import PaligemmaWrapper
 from cloud_track.rpc_communication.rpc_server import FmBackend
 require(torch.cuda.is_available(),"CUDA unavailable")
 class CheckedLlavaWrapper(LlavaWrapper):
  def run_inference(self, prompt, image):
   return super().run_inference(replace_original_prompt(prompt,a.prompt),image)
 wrapper=CheckedLlavaWrapper(model_name=str(path),system_prompt=SYSTEM)
 wrapper.model.eval()
 params=list(wrapper.model.parameters())
 require(all(x.device.type=="cuda" for x in params),"CPU offload detected")
 require(bool(getattr(wrapper.model,"is_loaded_in_4bit",False))==quant,"quantization mismatch")
 require(params[0].dtype==(torch.float16 if quant else torch.float32),"dtype mismatch")
 require(str(wrapper.model.config._name_or_path)==str(path),"loaded model path differs")
 require(not wrapper.model.generation_config.do_sample,"expected greedy generation")
 # Preserve original server's SAM-HQ detector construction even though candidate-only RPC does not use it.
 detector=get_detector("sam_hq")
 require(detector is not None,"original detector failed to load")
 class TaggedPipeline(DetectorVlmPipeline):
  def run_vlm_only_batch_profiled(self, images, description):
   result=super().run_vlm_only_batch_profiled(images,description)
   result["profile"]["e2e_vlm_id"]=a.model
   result["profile"]["e2e_model_index_sha256"]=h2
   result["profile"]["e2e_prompt_id"]=a.prompt
   result["profile"]["e2e_prompt_sha256"]=prompt_hash(a.prompt)
   return result
 pipeline=TaggedPipeline(wrapper,detector,overscan_value=50)
 require(pipeline.overscan_value==50,"overscan mismatch")
 session=a.out.resolve()/a.prompt/a.model/str(time.time_ns());session.mkdir(parents=True,exist_ok=False)
 os.environ["ECCT_CLOUD_METRICS_LOG"]=str(session/"rpc_metrics.jsonl")
 manifest={"model":a.model,"model_path":str(path),"model_config_sha256":h1,"weight_index_sha256":h2,
 "weight_shard_sizes":{n:(path/n).stat().st_size for n in shards},"source_hashes":sources,
 "launcher_sha256":sha(__file__),"system_prompt":SYSTEM,"prompt_id":a.prompt,"question":PROMPTS[a.prompt],"prompt_sha256":prompt_hash(a.prompt),"prompt_source_sha256":sha(HERE/"frozen_prompt.py"),"precision":str(params[0].dtype),"4bit":quant,
 "generation_config":wrapper.model.generation_config.to_dict(),"detector":"sam_hq","overscan":50,
 "gpu":torch.cuda.get_device_name(),"torch":torch.__version__,"transformers":transformers.__version__,
 "bitsandbytes":bitsandbytes.__version__,"accelerate":accelerate.__version__,"ip":a.ip,"port":a.port}
 (session/"startup_manifest.json").write_text(json.dumps(manifest,indent=2,default=str)+"\n")
 print("[CLOUD MODEL VERIFIED]",json.dumps(manifest,default=str),flush=True)
 print("[CLOUD RPC METRICS]",session,flush=True)
 FmBackend(pipeline).start(a.ip,a.port)
if __name__=="__main__":main()
