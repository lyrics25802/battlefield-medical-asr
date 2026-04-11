# Dataset Description

## Overview
The dataset consists of 50,000 audio samples (16kHz, mono) of French medical commands in battlefield noise conditions.

## Statistics

| Attribute | Value |
|-----------|-------|
| Total Samples | 50,000 |
| Speakers | 5 (2 real + 3 synthetic) |
| SNR Levels | 21 (-12dB to +10dB) |
| Duration | 3-5 seconds per sample |

## Speaker Distribution
| Speaker | Type | Samples | Percentage |
|---------|------|---------|------------|
| adam | synthetic | 10,114 | 20.2% |
| victor | real | 9,993 | 20.0% |
| nina | real | 9,985 | 20.0% |
| alice | synthetic | 9,972 | 19.9% |
| rachel | synthetic | 9,936 | 19.9% |

## Noise Distribution
| Noise Type | Samples | Percentage |
|------------|---------|------------|
| drone | 41,385 | 82.8% |
| helicopter | 17,530 | 35.1% |
| weather | 10,084 | 20.2% |
| background | 9,960 | 19.9% |
| weapon | 7,507 | 15.0% |
| radio | 4,848 | 9.7% |

## Medical Commands (50 in total)
Example commands:
- "Urgence absolue! Blessé critique"
- "Médecin requis immédiatement"
- "Injectez 0.5mg d'épinéphrine maintenant!"
- "Drone médical requis en coordonnées Delta-4"
- "Hémorragie de l'artère fémorale – garrot tactique insuffisant"
