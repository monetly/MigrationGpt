"""
Utilities for visualizing trajectories with Folium.

The previous version of this module depended on pandas DataFrames and the
pre-processing pipeline.  This rewrite keeps the visualization layer small:
you pass in two Polars Series (latitude and longitude in the same order) and
receive a Folium map depicting the track.
"""

from __future__ import annotations

from typing import List, Tuple

import folium
import polars as pl


Coordinate = Tuple[float, float]


def _series_to_coordinates(
    latitudes: pl.Series,
    longitudes: pl.Series,
) -> List[Coordinate]:
    """
    Pair Polars latitude and longitude Series into a coordinate list.
    """
    if not isinstance(latitudes, pl.Series) or not isinstance(longitudes, pl.Series):
        raise TypeError("latitudes and longitudes must be polars.Series instances")

    if latitudes.len() != longitudes.len():
        raise ValueError("latitudes and longitudes must be the same length")

    df = pl.DataFrame({"lat": latitudes, "lon": longitudes}).drop_nulls()
    if df.height == 0:
        raise ValueError("no coordinates left after dropping null values")

    return list(zip(df["lat"].to_list(), df["lon"].to_list()))


def create_trajectory_map(
    latitudes: pl.Series,
    longitudes: pl.Series,
    *,
    output_file: str | None = None,
    zoom_start: int = 4,
    path_color: str = "blue",
    path_weight: int = 3,
    show_markers: bool = True,
) -> folium.Map:
    """
    Build a Folium map from Polars latitude/longitude Series.

    Parameters
    ----------
    latitudes : pl.Series
        Series containing latitude values in decimal degrees.
    longitudes : pl.Series
        Series containing longitude values aligned to ``latitudes``.
    output_file : str, optional
        If provided, the generated map will be saved to this HTML file.
    zoom_start : int, default 4
        Initial zoom level for the map.
    path_color : str, default "blue"
        Color of the trajectory polyline.
    path_weight : int, default 3
        Line weight (in pixels) for the trajectory.
    show_markers : bool, default True
        Whether to add markers highlighting the start and end points.
    """
    coordinates = _series_to_coordinates(latitudes, longitudes)
    map_center = coordinates[0]
    folium_map = folium.Map(location=map_center, zoom_start=zoom_start)

    folium.PolyLine(
        coordinates,
        color=path_color,
        weight=path_weight,
        opacity=0.8,
    ).add_to(folium_map)

    if show_markers:
        folium.Marker(
            location=coordinates[0],
            popup="Start",
            icon=folium.Icon(color="green", icon="play"),
        ).add_to(folium_map)

        folium.Marker(
            location=coordinates[-1],
            popup="End",
            icon=folium.Icon(color="red", icon="stop"),
        ).add_to(folium_map)

    if output_file:
        folium_map.save(output_file)

    return folium_map


if __name__ == "__main__":
    # Example usage with dummy data for quick sanity checks.
    lat_series = pl.Series("lat", [48.77, 48.9, 49.3, 49.8, 50.1])
    lon_series = pl.Series("lon", [9.19, 9.8, 10.0, 10.4, 10.9])
    create_trajectory_map(
        lat_series,
        lon_series,
        output_file="example_trajectory.html",
        zoom_start=5,
    )
