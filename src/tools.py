"""
tools.py — NPI Reconciliation Agent tool functions.

Provides utility functions used by the agent pipeline:
  1. lookup_npi        — NPI lookup by number (CMS Registry API)
  2. search_npi        — NPI search by name / city / state
  3. get_lat_long      — Geocoding via OpenCage API
  4. calculate_distance — Geodesic distance via geopy
"""

import os

import requests
from dotenv import load_dotenv
from geopy.distance import geodesic

load_dotenv()


# ---------------------------------------------------------------------------
# CMS NPI Registry API configuration
# ---------------------------------------------------------------------------
_NPI_DETAILS_URL = "https://npiregistry.cms.hhs.gov/RegistryBack/npiDetails"
_NPI_SEARCH_URL = "https://npiregistry.cms.hhs.gov/RegistryBack/search"

_DEFAULT_PAYLOAD: dict = {
    "addressType": None,
    "aoFirstName": None,
    "aoLastName": None,
    "city": None,
    "country": None,
    "enumerationType": None,
    "exactMatch": False,
    "firstName": None,
    "lastName": None,
    "number": None,
    "organizationName": None,
    "postalCode": None,
    "skip": 0,
    "state": None,
    "taxonomyDescription": None,
}


def _parse_npi_record(record: dict) -> dict:
    """Convert a raw CMS API record into the flat dict the agent expects.

    Keys returned: npi_number, first_name, last_name, address_1,
    city, state, taxonomy, and the full raw record as `_raw`.
    """
    basic = record.get("basic", {})

    # Prefer LOCATION address, fall back to MAILING
    addresses = record.get("addresses", [])
    address = next(
        (a for a in addresses if a.get("addressPurpose") == "LOCATION"),
        next((a for a in addresses if a.get("addressPurpose") == "MAILING"), {}),
    )

    # Pick the primary taxonomy description
    taxonomies = record.get("taxonomies", [])
    primary_tax = next(
        (t for t in taxonomies if t.get("primary")),
        taxonomies[0] if taxonomies else {},
    )

    return {
        "npi_number": record.get("number"),
        "first_name": basic.get("firstName", ""),
        "last_name": basic.get("lastName", ""),
        "organization_name": basic.get("organizationName", ""),
        "address_1": address.get("addressLine1", ""),
        "city": address.get("city", ""),
        "state": address.get("state", ""),
        "taxonomy": primary_tax.get("desc", ""),
        "_raw": record,
    }


def lookup_npi(npi_id: str) -> dict | None:
    """Look up an NPI record by its number via the CMS Registry API.

    Returns a parsed dictionary with provider details, or *None* if the
    NPI number is not found or the request fails.
    """
    payload = {**_DEFAULT_PAYLOAD, "number": npi_id}
    try:
        resp = requests.post(_NPI_DETAILS_URL, json=payload, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        # The details endpoint returns a single record object
        if not data or data.get("number") is None:
            return None
        return _parse_npi_record(data)
    except Exception:
        return None


def search_npi(
    first_name: str | None = None,
    last_name: str | None = None,
    city: str | None = None,
    state: str | None = None,
) -> list[dict]:
    """Search the CMS NPI Registry by name, city, and/or state.

    Returns a list of parsed provider dictionaries (may be empty).
    """
    payload = {
        **_DEFAULT_PAYLOAD,
        "firstName": first_name,
        "lastName": last_name,
        "city": city,
        "state": state,
    }
    try:
        resp = requests.post(_NPI_SEARCH_URL, json=payload, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        # The search endpoint returns a list of record objects
        if not isinstance(data, list):
            return []
        return [_parse_npi_record(rec) for rec in data]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# OpenCage Geocoding API
# ---------------------------------------------------------------------------
_OPENCAGE_URL = "https://api.opencagedata.com/geocode/v1/json"
_OPENCAGE_API_KEY = os.environ.get("OPENCAGE_API_KEY", "")

# In-memory cache to avoid redundant API calls for the same query
_geocode_cache: dict[str, tuple[float, float]] = {}


def get_lat_long(address: str) -> tuple[float, float]:
    """Return (latitude, longitude) for an address string via OpenCage.

    Accepts any location string — a full street address, city/state,
    hospital name + state, zip code, etc.  More detail = more precision.
    Examples: "123 Main St, Seattle, WA 98101", "Chicago, IL",
              "Carilion Medical Center, VA".

    Results are cached in-memory. Falls back to (0.0, 0.0) if the API
    call fails or returns no results.
    """
    if address in _geocode_cache:
        return _geocode_cache[address]

    try:
        resp = requests.get(
            _OPENCAGE_URL,
            params={"key": _OPENCAGE_API_KEY, "q": address, "limit": 1},
            timeout=10,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        if results:
            geo = results[0]["geometry"]
            coords = (geo["lat"], geo["lng"])
            _geocode_cache[address] = coords
            return coords
    except Exception:
        pass

    return (0.0, 0.0)


def calculate_distance(
    coord1: tuple[float, float],
    coord2: tuple[float, float],
) -> float:
    """Compute the geodesic distance in **miles** between two lat/long pairs."""
    return geodesic(coord1, coord2).miles
