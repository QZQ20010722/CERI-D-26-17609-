"""Use the study font when installed and a bundled serif face otherwise."""
from matplotlib.font_manager import FontProperties, findfont

FAMILY = 'Times New Roman'
try:
    findfont(FontProperties(family=FAMILY, weight='bold'), fallback_to_default=False)
except ValueError:
    FAMILY = 'DejaVu Serif'
    print('Times New Roman Bold unavailable. Rendering with DejaVu Serif.')
