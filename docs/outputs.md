# Outputs

What `scan` stores for each photo.

| Output | Content |
|---|---|
| `meta` | capture time with sub-second precision; camera make, model and serial number; width and height of the analysed image |
| `embedding` | L2-normalised image embedding from an image-text model (SigLIP 2, so400m at 384 px), stored as float16 |
| `focus` | one number, see below |
| `exposure` | `clip_high`, `clip_low`, `median`, see below |
| `faces` | list of faces from InsightFace `buffalo_l`: `box` (x1, y1, x2, y2 as fractions of the analysed image), `confidence`, 106 landmark points, 512-number embedding (float16), `focus` of the box |

`eyes_open` and `smile` are not stored. They are computed from the
stored landmarks whenever a face is printed: `eyes_open` from the eye
aspect ratio (10 = wide open, 0 = closed), `smile` from mouth-corner
lift (5 = neutral, 10 = broad smile, 0 = frown). They are display
values only and MUST NOT feed any ranking.

**focus.** Laplacian variance of the luma at full analysed resolution,
computed per tile on a 16 x 16 grid; the value is the mean of the top
10% of tiles. A sharp subject on a blurred background therefore scores
as sharp. A face's `focus` is the Laplacian variance inside its box.
The values are raw: they are comparable between frames of one burst,
not between cameras, ISO settings or picture styles.

**exposure.** On the 8-bit analysed image: `clip_high` is the fraction
of pixels with any channel >= 254, `clip_low` the fraction with every
channel <= 1, `median` the median luma in 0..1.

## Analysed image

- JPEG: the file itself. So is a PNG, which is not a photo but may be
  the image of the window's face search.
- RAW: the largest embedded JPEG preview. The sensor data is not
  decoded.

The EXIF orientation of the containing file is applied before any
analysis. All boxes and sizes refer to this oriented image, the
*analysed image*.

Files named `.jpg`, `.jpeg` or `.nef`, in any case, are photos. Other
files are ignored.

## Known limitations

- Scores describe the camera's JPEG rendering, not the sensor data:
  highlights clip earlier than in the RAW, and picture style,
  in-camera sharpening and noise reduction are baked in.
- A camera that embeds only a small preview gives a meaningless
  `focus`.
- A RAW file and its JPEG twin from the same shot form a two-frame
  burst.
- The InsightFace `buffalo_l` weights are licensed for non-commercial
  use.
