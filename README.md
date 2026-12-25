# \# FASReTrack

# 

# \*\*Failure-Aware Semantic Target Re-acquisition for UAV Visual Tracking via Edge–Cloud Collaboration\*\*

# 

# This repository provides the core implementation of FASReTrack, a failure-aware edge–cloud collaborative framework for natural-language-specified visual target tracking on resource-constrained UAV platforms under unreliable network connectivity.

# 

# \## 1. Overview

# 

# FASReTrack separates continuous onboard target localization from on-demand cloud semantic verification. Lightweight detection and tracking models operate on the edge device, while a vision–language model (VLM) deployed on the cloud server performs semantic target verification during initialization and re-acquisition.

# 

# The framework incorporates two failure-aware triggering strategies:

# 

# \- \*\*Dual-OR:\*\* Triggers target re-detection based on tracking confidence and motion inconsistency.

# \- \*\*Weighted Fusion:\*\* Integrates confidence-based and motion-based risk indicators into a unified decision score.

# 

# Both strategies support semantic target re-acquisition, network-aware degraded execution, and automatic restoration of cloud-assisted verification after connectivity recovery.

# 

# \## 2. Main Features

# 

# \- Natural-language-based target initialization.

# \- Lightweight onboard target detection and continuous tracking.

# \- Failure-aware target re-detection using Dual-OR and Weighted Fusion.

# \- Candidate-level semantic verification using a cloud-side VLM.

# \- Communication-efficient edge–cloud collaboration.

# \- Local degraded execution during network failures.

# \- Automatic recovery of cloud-assisted verification after network restoration.

# 

# \## 3. Repository Structure

# 

# ```text

# FASReTrack/

# ├── README.md

# ├── THIRD\_PARTY\_NOTICES.md

# ├── .gitignore

# ├── edge/

# │   ├── eval\_fasretrack.py

# │   ├── fusion.py

# │   ├── kalman\_tracker.py

# │   ├── rknn\_tracker.py

# │   ├── rknn\_yolo\_fixed.py

# │   ├── rknn\_client\_ecct\_weaknet\_v2.py

# │   └── requirements.txt

# ├── cloud/

# │   ├── start\_s4\_cloud.py

# │   ├── frozen\_prompt.py

# │   ├── cloud\_source\_hashes.json

# │   └── requirements.txt

# ├── gateway/

# │   ├── server.py

# │   └── requirements.txt

# └── datasets/

# &#x20;   └── FASReTrack-60/

# &#x20;       ├── README.md

# &#x20;       ├── split.json

# &#x20;       ├── sequence\_manifest.csv

# &#x20;       ├── target\_descriptions.json

# &#x20;       └── sequences/

# ```

# 

# \## 4. Core Implementation

# 

# | File | Description |

# |---|---|

# | `edge/eval\_fasretrack.py` | Main tracking pipeline, failure-aware triggering, semantic re-acquisition, and network-aware execution |

# | `edge/fusion.py` | Weighted Fusion decision strategy |

# | `edge/kalman\_tracker.py` | Kalman filtering and motion prediction |

# | `edge/rknn\_tracker.py` | RKNN-based NanoTrack inference |

# | `edge/rknn\_yolo\_fixed.py` | RKNN-based YOLOv8n candidate generation |

# | `edge/rknn\_client\_ecct\_weaknet\_v2.py` | Edge-side communication and network failure handling |

# | `cloud/start\_s4\_cloud.py` | Cloud-side semantic verification service entry point |

# | `cloud/frozen\_prompt.py` | Semantic verification prompt |

# | `gateway/server.py` | Communication gateway between the edge device and cloud server |

# 

# \## 5. Experimental Platform

# 

# The core implementation is designed for the following edge–cloud configuration.

# 

# | Component | Configuration |

# |---|---|

# | Edge device | Rockchip RK3588 |

# | Edge accelerator | Rockchip NPU |

# | Candidate detector | YOLOv8n (RKNN INT8) |

# | Continuous tracker | NanoTrack |

# | Motion prediction | Kalman filter |

# | Cloud GPU | NVIDIA GeForce RTX 5090 |

# | Vision–language model | LLaVA-1.5-13B |

# | Communication | Edge–gateway–cloud RPC |

# 

# The framework selectively invokes cloud semantic verification while maintaining lightweight continuous tracking on the edge device.

# 

# \## 6. Failure-Aware Triggering Strategies

# 

# FASReTrack provides two alternative triggering strategies within the same tracking framework.

# 

# \### Dual-OR

# 

# Dual-OR initiates target re-detection when either the tracking confidence falls below a predefined threshold or persistent motion inconsistency is detected.

# 

# \### Weighted Fusion

# 

# Weighted Fusion combines confidence-based and motion-based risk indicators through a weighted decision function.

# 

# The core implementation of Weighted Fusion is provided in `edge/fusion.py`.

# 

# The two strategies share the same candidate generation, semantic verification, tracker reinitialization, and network-aware execution mechanisms.

# 

# The strategy can be selected through the corresponding environment variable:

# 

# ```bash

# \# Dual-OR

# export S9\_WEIGHTED=0

# 

# \# Weighted Fusion

# export S9\_WEIGHTED=1

# ```

# 

# \## 7. FASReTrack-60

# 

# FASReTrack-60 is a collection of 60 UAV tracking sequences selected from three publicly available tracking benchmarks:

# 

# \- DTB70

# \- UAV123

# \- UAV20L

# 

# The dataset is divided into two disjoint subsets.

# 

# | Subset | Number of sequences | Purpose |

# |---|---:|---|

# | Development set | 12 | Parameter selection |

# | Validation set | 48 | Tracking performance evaluation |

# | Total | 60 | — |

# 

# The repository provides the following dataset-related files:

# 

# \- `split.json`: Sequence partition information.

# \- `sequence\_manifest.csv`: Sequence-level metadata.

# \- `target\_descriptions.json`: Natural-language target descriptions.

# \- `sequences/\*/language.txt`: Individual target description files.

# 

# The original image sequences, videos, and ground-truth annotation files are not redistributed in this repository. Users should obtain the original datasets from their respective official sources.

# 

# \## 8. Environment and Dependencies

# 

# The edge, gateway, and cloud components have separate dependency requirements.

# 

# \### Edge Device

# 

# ```bash

# pip install -r edge/requirements.txt

# ```

# 

# The edge device additionally requires a compatible Rockchip RKNN runtime and the corresponding YOLOv8n and NanoTrack RKNN model files.

# 

# \### Gateway

# 

# ```bash

# pip install -r gateway/requirements.txt

# ```

# 

# \### Cloud Server

# 

# ```bash

# pip install -r cloud/requirements.txt

# ```

# 

# The cloud server requires a compatible PyTorch and CUDA environment, together with the LLaVA-1.5-13B model.

# 

# \### External CloudTrack Dependency

# 

# The cloud-side service and communication gateway build upon CloudTrack and require compatible RPC and candidate-level semantic verification interfaces.

# 

# Third-party CloudTrack source code is not redistributed in this repository. Users should obtain the required external components from their original sources and comply with their respective licensing terms.

# 

# The original CloudTrack implementation may require additional adaptation to support the interfaces used by FASReTrack.

# 

# Pretrained model weights are not included in this repository.

# 

# \## 9. Usage

# 

# The framework follows an edge–gateway–cloud execution architecture.

# 

# 1\. Prepare the required models and runtime environments.

# 2\. Configure the cloud-side semantic verification service.

# 3\. Start the cloud service.

# 4\. Configure and start the communication gateway.

# 5\. Select the Dual-OR or Weighted Fusion strategy.

# 6\. Run the edge-side tracking pipeline with the corresponding image sequence and natural-language target description.

# 

# The main entry points are:

# 

# ```text

# Cloud:   cloud/start\_s4\_cloud.py

# Gateway: gateway/server.py

# Edge:    edge/eval\_fasretrack.py

# ```

# 

# Model paths, dataset paths, network addresses, and external dependencies should be configured according to the local deployment environment.

# 

# \## 10. Code and Data Availability

# 

# This repository provides the core implementation of FASReTrack, together with the sequence splits and natural-language target descriptions of FASReTrack-60.

# 

# The release focuses on the principal algorithmic components of the proposed framework rather than the complete experimental infrastructure.

# 

# Detailed experimental results are available from the corresponding author upon reasonable request.

# 

# \## 11. Third-Party Components

# 

# FASReTrack builds upon several external research projects and pretrained models, including:

# 

# \- NanoTrack

# \- YOLOv8

# \- LLaVA

# \- CloudTrack

# \- Rockchip RKNN

# 

# We acknowledge the contributions of the original authors and developers.

# 

# All third-party components remain subject to their respective licenses and terms of use. See `THIRD\_PARTY\_NOTICES.md` for additional information.

# 

# \## 12. Citation

# 

# If you find FASReTrack useful in your research, please cite our paper:

# 

# \*\*Failure-Aware Semantic Target Re-acquisition for UAV Visual Tracking via Edge–Cloud Collaboration\*\*

# 

# The full bibliographic information will be updated upon publication.

# 

# \## 13. Contact

# 

# For questions regarding the implementation, dataset configuration, or experimental protocols, please open an issue in this repository.

# 

# \*\*Project repository:\*\* https://github.com/ZengZ111/FASReTrack

