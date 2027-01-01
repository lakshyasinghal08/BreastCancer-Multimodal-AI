"""Route registry aggregating all MammoSense API routers."""

from fastapi import APIRouter

from .assistant import router as assistant_router
from .auth import router as auth_router
from .cases import router as cases_router
from .counterfactual import router as counterfactual_router
from .demo import router as demo_router
from .enterprise import router as enterprise_router
from .inference import router as inference_router
from .ops import router as ops_router
from .patients import router as patients_router
from .presets import router as presets_router
from .registry import router as registry_router
from .research import router as research_router
from .system import router as system_router

api_router = APIRouter()
api_router.include_router(system_router)
api_router.include_router(auth_router)
api_router.include_router(patients_router)
api_router.include_router(counterfactual_router)
api_router.include_router(cases_router)
api_router.include_router(registry_router)
api_router.include_router(presets_router)
api_router.include_router(demo_router)
api_router.include_router(assistant_router)
api_router.include_router(research_router)
api_router.include_router(ops_router)
api_router.include_router(enterprise_router)
api_router.include_router(inference_router)
