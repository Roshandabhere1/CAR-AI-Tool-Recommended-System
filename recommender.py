def recommend_tool(detections: list):
    """
    Recommends a rescue tool based on the detected damages.
    Args:
        detections (list): List of detected damage classes (e.g., 'Front Damage', 'Glass Brack')
    Returns:
        dict: {'tool': '...', 'reason': '...'}
    """
    # The classes according to data.yaml:
    # 'Glass Brack', 'Right Door Damage ', 'Left Door Damage ', 'Front Damage', 'Back Damage', 'Dent'
    
    if not detections:
        return {
            "tool": "None",
            "reason": "No significant damage detected that requires a rescue tool."
        }

    # Clean up strings just in case due to trailing spaces in data.yaml
    detections = [d.strip() for d in detections]

    # Check for heavy structural damage requiring a Cutter
    cutter_triggers = ["Front Damage", "Back Damage", "Glass Brack"]
    if any(trigger in detections for trigger in cutter_triggers):
        return {
            "tool": "Cutter",
            "reason": "Severe structural damage or broken glass detected. A Cutter is required to cut through pillars, roof beams, or heavy structures to safely extricate passengers."
        }

    # Check for side damage requiring a Spreader
    spreader_triggers = ["Right Door Damage", "Left Door Damage"]
    if any(trigger in detections for trigger in spreader_triggers):
        return {
            "tool": "Spreader",
            "reason": "Side damage detected. A Spreader is required to pry open jammed doors, pull steering columns, or create space for rescue."
        }
    
    # If only Dent or minor unrecognizable damages
    return {
        "tool": "None",
        "reason": "Only minor damage (like dents) detected. Heavy rescue tools are likely not required."
    }
