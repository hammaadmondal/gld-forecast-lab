"""Pages and JSON endpoints. The page is one template; the browser draws charts from the JSON."""
from __future__ import annotations

from functools import wraps

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET

from . import results as R


def api(fn):
    """GET only; an InputError becomes a 400 with a message the page shows."""
    @require_GET
    @wraps(fn)
    def wrapper(request, *args, **kwargs):
        try:
            return JsonResponse(fn(request, *args, **kwargs), safe=False)
        except R.InputError as exc:
            return JsonResponse({"error": str(exc)}, status=400)
        except Exception as exc:  # a fit that fails to converge, for example
            return JsonResponse({"error": f"The calculation failed: {exc}"}, status=500)
    return wrapper


def _h(request) -> int:
    h = request.GET.get("h", "1")
    if h not in ("1", "5"):
        raise R.InputError("The horizon must be 1 or 5 days.")
    return int(h)


@require_GET
def index(request):
    return render(request, "dashboard/index.html")


@api
def meta(request):
    return R.meta()


@api
def run(request, key):
    R.load_run(key)
    return R.run_payload(key)


@api
def score(request):
    key = request.GET.get("key", "")
    R.load_run(key)
    return R.score(key, _h(request), request.GET.get("from"), request.GET.get("to"))


@api
def dm(request):
    g = request.GET
    key = g.get("key", "")
    R.load_run(key)
    return R.dm(key, _h(request), g.get("race", "mean"), g.get("a", ""), g.get("b", ""), g.get("from"), g.get("to"))


@api
def series(request):
    return R.series(request.GET.get("name", "gld"))


@api
def lab(request):
    return R.lab(R.lab_request(request.GET))
