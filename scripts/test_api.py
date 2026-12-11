"""
Task 4 – call and test the two endpoints of the running API.

Usage:  python scripts/test_api.py              (API on http://localhost:5000)
        python scripts/test_api.py http://host:port
"""
import json
import sys

import requests

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5000"

CAMRY = {"Make": "Toyota", "Type": "Camry", "Year": 2018, "Origin": "Saudi", "Color": "White",
         "Options": "Semi Full", "Engine_Size": 2.5, "Fuel_Type": "Gas", "Gear_Type": "Automatic",
         "Mileage": 120000, "Region": "Riyadh", "Price": 62000}
LAND_CRUISER = {"Make": "Toyota", "Type": "Land Cruiser", "Year": 2020, "Origin": "Saudi", "Color": "Black",
                "Options": "Full", "Engine_Size": 4.6, "Fuel_Type": "Gas", "Gear_Type": "Automatic",
                "Mileage": 45000, "Region": "Jeddah", "Price": 290000}
HILUX = {"Make": "Toyota", "Type": "Hilux", "Year": 2012, "Origin": "Saudi", "Color": "White",
         "Options": "Standard", "Engine_Size": 2.7, "Fuel_Type": "Gas", "Mileage": 310000,
         "Region": "Qassim", "Price": 38000}
ACCENT = {"Make": "Hyundai", "Type": "Accent", "Year": 2019, "Origin": "Saudi", "Color": "Silver",
          "Engine_Size": 1.6, "Fuel_Type": "Gas", "Gear_Type": "Automatic", "Mileage": 80000,
          "Region": "Al-Medina", "Price": 33000}


def call(method, path, body=None):
    r = requests.request(method, BASE + path, json=body, timeout=30)
    print(f"\n>>> {method} {path}  ->  HTTP {r.status_code}")
    if body is not None:
        print("request :", json.dumps(body, ensure_ascii=False)[:300])
    print("response:", json.dumps(r.json(), indent=2, ensure_ascii=False)[:3000])
    return r


if __name__ == "__main__":
    call("GET", "/")
    # Route 1 – best regression model
    call("POST", "/predict/price", CAMRY)
    call("POST", "/predict/price", {"cars": [LAND_CRUISER, HILUX, ACCENT]})
    # Route 2 – best classification model
    call("POST", "/predict/class", {"target": "Gear_Type", "cars": [HILUX, CAMRY]})
    call("POST", "/predict/class", {"target": "Options", "cars": [LAND_CRUISER, ACCENT]})
    # Error handling
    call("POST", "/predict/price", {"Make": "Toyota", "Year": "two thousand"})
    call("POST", "/predict/class", {"target": "Color", "Make": "Toyota"})
