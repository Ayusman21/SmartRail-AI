"""Cosmetic display-name mappings for synthetic route and station IDs.

The underlying dataset and trained OneHotEncoder use `Route_1`..`Route_20` and
`Station_1`..`Station_50`. These helpers present human-readable names in the UI
while keeping the exact encoded keys for model inference.
"""

from __future__ import annotations

ROUTE_DISPLAY_NAMES: dict[str, str] = {
    "Route_1": "New Delhi – Mumbai Central",
    "Route_2": "Howrah – New Delhi",
    "Route_3": "Mumbai CSMT – Pune",
    "Route_4": "Chennai Central – Bengaluru City",
    "Route_5": "New Delhi – Agra Cantt",
    "Route_6": "Bengaluru City – Hyderabad Deccan",
    "Route_7": "Ahmedabad – Mumbai Central",
    "Route_8": "Kolkata Sealdah – Patna Jn",
    "Route_9": "Jaipur – New Delhi",
    "Route_10": "Lucknow Charbagh – Varanasi Jn",
    "Route_11": "Secunderabad – Visakhapatnam",
    "Route_12": "Pune – Nagpur",
    "Route_13": "Chennai Egmore – Madurai Jn",
    "Route_14": "Kochi Ernakulam – Thiruvananthapuram",
    "Route_15": "Bhopal – Indore",
    "Route_16": "Chandigarh – Amritsar",
    "Route_17": "Surat – Vadodara",
    "Route_18": "Guwahati – New Jalpaiguri",
    "Route_19": "Bhubaneswar – Puri",
    "Route_20": "Kanpur Central – Prayagraj",
}

STATION_DISPLAY_NAMES: dict[str, str] = {
    "Station_1": "New Delhi (NDLS)",
    "Station_2": "Mumbai CSMT (CSMT)",
    "Station_3": "Howrah Jn (HWH)",
    "Station_4": "Chennai Central (MAS)",
    "Station_5": "KSR Bengaluru (SBC)",
    "Station_6": "Secunderabad Jn (SC)",
    "Station_7": "Pune Jn (PUNE)",
    "Station_8": "Ahmedabad Jn (ADI)",
    "Station_9": "Jaipur Jn (JP)",
    "Station_10": "Lucknow Charbagh (LKO)",
    "Station_11": "Patna Jn (PNBE)",
    "Station_12": "Kolkata Sealdah (SDAH)",
    "Station_13": "Nagpur Jn (NGP)",
    "Station_14": "Bhopal Jn (BPL)",
    "Station_15": "Kanpur Central (CNB)",
    "Station_16": "Varanasi Jn (BSB)",
    "Station_17": "Surat (ST)",
    "Station_18": "Vadodara Jn (BRC)",
    "Station_19": "Agra Cantt (AGC)",
    "Station_20": "Prayagraj Jn (PRYJ)",
    "Station_21": "Visakhapatnam (VSKP)",
    "Station_22": "Vijayawada Jn (BZA)",
    "Station_23": "Madurai Jn (MDU)",
    "Station_24": "Coimbatore Jn (CBE)",
    "Station_25": "Ernakulam Jn (ERS)",
    "Station_26": "Thiruvananthapuram Central (TVC)",
    "Station_27": "Bhubaneswar (BBS)",
    "Station_28": "Puri (PURI)",
    "Station_29": "Guwahati (GHY)",
    "Station_30": "New Jalpaiguri (NJP)",
    "Station_31": "Chandigarh (CDG)",
    "Station_32": "Amritsar Jn (ASR)",
    "Station_33": "Ludhiana Jn (LDH)",
    "Station_34": "Jammu Tawi (JAT)",
    "Station_35": "Dehradun (DDN)",
    "Station_36": "Haridwar (HW)",
    "Station_37": "Indore Jn (INDB)",
    "Station_38": "Gwalior Jn (GWL)",
    "Station_39": "Jhansi Jn (VGLJ)",
    "Station_40": "Jodhpur Jn (JU)",
    "Station_41": "Udaipur City (UDZ)",
    "Station_42": "Kota Jn (KOTA)",
    "Station_43": "Raipur Jn (R)",
    "Station_44": "Bilaspur Jn (BSP)",
    "Station_45": "Ranchi (RNC)",
    "Station_46": "Tatanagar Jn (TATA)",
    "Station_47": "Mysuru Jn (MYS)",
    "Station_48": "Mangaluru Central (MAQ)",
    "Station_49": "Kalyan Jn (KYN)",
    "Station_50": "Thane (TNA)",
}


def format_route(route_id: str) -> str:
    """Return human-readable route label for a route ID."""
    return ROUTE_DISPLAY_NAMES.get(route_id, route_id)


def format_station(station_id: str) -> str:
    """Return human-readable station label for a station ID."""
    return STATION_DISPLAY_NAMES.get(station_id, station_id)
