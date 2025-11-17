# core/urls.py

from django.urls import path
from . import views # Import the views.py file from this same folder

urlpatterns = [
    # This one line tells Django:
    # "When you get a request for the homepage (""),
    # run the function named 'index' from the 'views.py' file."
    path('', views.index, name='index'),
]