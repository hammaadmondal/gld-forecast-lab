"""Django settings for the horserace dashboard. No database, no accounts, nothing stored.

Runs the same way locally (python manage.py runserver) and on Vercel. Settings that differ by
deployment come from environment variables:
    DJANGO_SECRET_KEY      any long random string (the app has no sessions or logins, but set it)
    DJANGO_DEBUG           "1" to show Django's debug pages (never on a public deployment)
    DJANGO_ALLOWED_HOSTS   extra host names, comma separated (Vercel's own *.vercel.app is allowed)
"""
import os
import warnings
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent      # repository root
PROJECT_ROOT = BASE_DIR                                 # forecasting/, app/runs/, data/

SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "dev-only-key-the-app-stores-nothing")
DEBUG = os.environ.get("DJANGO_DEBUG", "") == "1"
ALLOWED_HOSTS = ["127.0.0.1", "localhost", "[::1]", ".vercel.app"]
ALLOWED_HOSTS += [h.strip() for h in os.environ.get("DJANGO_ALLOWED_HOSTS", "").split(",") if h.strip()]
if os.environ.get("VERCEL_URL"):
    ALLOWED_HOSTS.append(os.environ["VERCEL_URL"])

INSTALLED_APPS = ["django.contrib.staticfiles", "dashboard"]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.middleware.gzip.GZipMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]
ROOT_URLCONF = "horserace_site.urls"
TEMPLATES = [{"BACKEND": "django.template.backends.django.DjangoTemplates", "DIRS": [], "APP_DIRS": True,
              "OPTIONS": {"context_processors": []}}]
WSGI_APPLICATION = "horserace_site.wsgi.application"
DATABASES = {}
USE_TZ = True

STATIC_URL = "/static/"
STATIC_ROOT = BASE_DIR / "staticfiles"     # Vercel runs collectstatic and serves this from its CDN
WHITENOISE_USE_FINDERS = True              # runserver serves static files without collectstatic
# staticfiles/ only exists after collectstatic (on Vercel); locally the finders serve the files
warnings.filterwarnings("ignore", message="No directory at")

SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "no-referrer"
X_FRAME_OPTIONS = "DENY"
