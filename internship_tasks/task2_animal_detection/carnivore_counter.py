def count_carnivores(detections):
    """Return the number of detections classified as carnivores."""
    return sum(1 for item in detections if item.get("name") in {"cat", "dog", "bear"})
