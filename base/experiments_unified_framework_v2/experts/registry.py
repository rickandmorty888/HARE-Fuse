from __future__ import annotations

import sys
from pathlib import Path


from .base import ModalityExpert

from .sklearn_experts import (
    ADHD200SMRIExpert,
    BOLDPCAExpert,
    BOLDTemporalExpert,

    DTIExpert,

    DemographicExpert,

    DynamicFCDistributionExpert,

    FCExpert,

    RSMRIExpert,

    SMRIExpert,

    TaskFMRIExpert,

    TemporalStabilityExpert,

)

from .torch_fc_experts import (
    FCMatrixTokenExpert,
    GraphAwareFCExpert,
    MaskedEdgeAdapterExpert,
    SMRI_MLPExpert,
)

_WORKSPACE_EXPERIMENTS = Path(__file__).resolve().parents[2] / "experiments"
if str(_WORKSPACE_EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_EXPERIMENTS))
from hare_roi_aware_experts import SignedROIAwareGraphExpert, TemporalConvEvidenceExpert
from .pretrained_connectome_experts import ADHDPretrainedTemporalConnectomeExpert

from .adhd_astnet_style_expert import ADHDASTNetStyleExpert

from .abide_sota_push_experts import (

    AtlasConsistencyDistillationExpert,

    AuxiliaryContrastiveConnectomeExpert,

    GeometricConnectomeExpert,

    GraphSSLConnectomeExpert,

    LongRangeWalkConnectomeExpert,

)





EXPERTS = {

    "fc": FCExpert,

    "bold_pca": BOLDPCAExpert,

    "bold_temporal": BOLDTemporalExpert,

    "demographic": DemographicExpert,

    "dynamic_fc_distribution": DynamicFCDistributionExpert,

    "smri": SMRIExpert,
    "adhd200_smri": ADHD200SMRIExpert,
    "rsmri": RSMRIExpert,

    "dti": DTIExpert,

    "task_fmri": TaskFMRIExpert,

    "temporal_stability": TemporalStabilityExpert,

    "fc_matrix_token": FCMatrixTokenExpert,

    "graph_aware_fc": GraphAwareFCExpert,
    "signed_roi_aware_graph": SignedROIAwareGraphExpert,
    "smri_mlp": SMRI_MLPExpert,
    "temporal_conv_evidence": TemporalConvEvidenceExpert,
    "masked_edge_adapter": MaskedEdgeAdapterExpert,

    "aux_contrastive_connectome": AuxiliaryContrastiveConnectomeExpert,

    "geometric_connectome": GeometricConnectomeExpert,

    "longrange_walk_connectome": LongRangeWalkConnectomeExpert,

    "atlas_consistency_distill": AtlasConsistencyDistillationExpert,

    "graph_ssl_connectome": GraphSSLConnectomeExpert,

    "adhd_pretrained_temporal_connectome": ADHDPretrainedTemporalConnectomeExpert,

    "pretrained_temporal_connectome": ADHDPretrainedTemporalConnectomeExpert,

    "adhd_astnet_style": ADHDASTNetStyleExpert,

}





def create_expert(name: str, **kwargs) -> ModalityExpert:

    key = name.lower()

    if key not in EXPERTS:

        raise KeyError(f"Unknown expert '{name}'. Available: {sorted(EXPERTS)}")

    return EXPERTS[key](**kwargs)





def list_experts() -> list[str]:

    return sorted(EXPERTS)
