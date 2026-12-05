from django.urls import path

from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("api/meta", views.meta),
    path("api/run/<str:key>", views.run),
    path("api/score", views.score),
    path("api/dm", views.dm),
    path("api/series", views.series),
    path("api/lab", views.lab),
]
