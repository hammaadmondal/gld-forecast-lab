#!/usr/bin/env python
"""Run the forecasting horserace app (Django):

    pip install -r requirements.txt
    python manage.py runserver          # then open http://127.0.0.1:8000
"""
import os
import sys


def main() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "horserace_site.settings")
    from django.core.management import execute_from_command_line
    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
