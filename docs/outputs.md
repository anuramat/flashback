# Outputs

What `scan` stores for each photo.

| Output | Content |
|---|---|
| `meta` | capture time with sub-second precision; camera make, model and serial number; width and height of the analysed image |
| `embedding` | L2-normalised image embedding from an image-text model (SigLIP 2, so400m at 384 px), stored as float16 |
| `focus` | one number, see below |
| `exposure` | `clip_high`, `clip_low`, `median`, see below |
| `shake` | one number, see below |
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

**shake.** How much longer the blur of the photo is along one
direction than across it, which is what a camera that moved during the
exposure leaves behind. It is about 0.5 for a sharp photo and about 2
for a shaken one, and does not depend on the size of the image: a
shake counts by the share of the frame that it crosses.

- The luma is reduced to a long side of about 2048 pixels, and that
  picture is halved for as long as its short side is at least 64.
- On each of these pictures, and along each of four directions (right,
  down and the two diagonals), the slope of the luma from one pixel to
  the next is compared with the slope 1, 2 and 3 steps further on: the
  mean of their product, as a share of the mean squared slope. A sharp
  edge has its slope in one place; an edge that is blurred along the
  direction has it all along the blur.
- The area below these shares, from 0 to 3 steps apart, times the
  length of a step, is the length that edges are spread over along the
  direction. With `a`, `b`, `c` and `d` the squares of the four
  lengths, in the order right, down-right, down, down-left, the shake
  of a picture is the fourth root of `(a - c)^2 + (b - d)^2`. The
  value is the largest shake among the pictures; 0 if the image is too
  small for any.

It was checked on the 350 scenes of Kaggle's `kwentar/blur-dataset`,
each taken sharp, with the camera moved and out of focus, by phones
and cameras:

- a shaken photo has a higher value than a sharp one of another scene
  in 99.2% of the pairs, and than one out of focus in 91.7%; ordering
  by `focus` puts the shaken one first in 86% of the pairs with a
  sharp one;
- above 1.0 are 96% of the shaken photos, 5% of the sharp ones and 49%
  of those out of focus, which are far out of focus in that set;
- the sharp photos, blurred along a line of 2 pixels at a long side of
  2048, a thousandth of the frame, have a higher value than the
  untouched ones in 96% of the pairs; with 5 pixels, in 99.5%.

What it does not tell:

- A subject that moved in an otherwise sharp frame: the sharp rest
  outweighs it.
- A blur along edges that all run in one direction, as of blinds or a
  fence.
- A blur to all sides raises the value too, by less.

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
