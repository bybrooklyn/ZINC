/* PNG/JPEG from memory to 8-bit RGB through Wuffs (wuffs-v0.4.c, see README). Alpha is
 * dropped, not composited (as stb_image did with 3 channels requested). */
#define WUFFS_IMPLEMENTATION
#define WUFFS_CONFIG__STATIC_FUNCTIONS
#define WUFFS_CONFIG__MODULES
#define WUFFS_CONFIG__MODULE__BASE
#define WUFFS_CONFIG__MODULE__ADLER32
#define WUFFS_CONFIG__MODULE__CRC32
#define WUFFS_CONFIG__MODULE__DEFLATE
#define WUFFS_CONFIG__MODULE__ZLIB
#define WUFFS_CONFIG__MODULE__PNG
#define WUFFS_CONFIG__MODULE__JPEG
#include "wuffs-v0.4.c"

/* Return codes (mirrored in image.zig). */
enum { ZINC_IMG_OK, ZINC_IMG_FORMAT, ZINC_IMG_HEADER, ZINC_IMG_TOO_LARGE, ZINC_IMG_ALLOC, ZINC_IMG_DECODE };

/* Work buffer cap: progressive JPEG keeps all coefficients (~10 bytes a pixel at 4:4:4). */
#define WORKBUF_PER_PIXEL 16u
#define WORKBUF_SLACK (1u << 20)

void zinc_image_free(uint8_t *rgb) { free(rgb); }

int zinc_image_decode(const uint8_t *data, size_t len, uint32_t max_dim, uint64_t max_area, uint8_t **rgb,
                     uint32_t *w_out, uint32_t *h_out) {
  *rgb = NULL;
  *w_out = *h_out = 0;
  if (!data || len == 0) return ZINC_IMG_FORMAT;
  wuffs_base__slice_u8 s = wuffs_base__make_slice_u8((uint8_t *)data, len);
  int32_t cc = wuffs_base__magic_number_guess_fourcc(s, true);
  wuffs_base__image_decoder *dec = NULL;
  if (cc == WUFFS_BASE__FOURCC__PNG)
    dec = wuffs_png__decoder__alloc_as__wuffs_base__image_decoder();
  else if (cc == WUFFS_BASE__FOURCC__JPEG)
    dec = wuffs_jpeg__decoder__alloc_as__wuffs_base__image_decoder();
  else
    return ZINC_IMG_FORMAT;
  if (!dec) return ZINC_IMG_ALLOC;

  int rc = ZINC_IMG_HEADER;
  uint8_t *px = NULL, *work = NULL;
  wuffs_base__io_buffer src = wuffs_base__ptr_u8__reader((uint8_t *)data, len, true);
  wuffs_base__image_config ic;
  wuffs_base__status st = wuffs_base__image_decoder__decode_image_config(dec, &ic, &src);
  if (!wuffs_base__status__is_ok(&st)) goto out;
  uint32_t w = wuffs_base__pixel_config__width(&ic.pixcfg);
  uint32_t h = wuffs_base__pixel_config__height(&ic.pixcfg);
  if (w == 0 || h == 0) goto out;
  rc = ZINC_IMG_TOO_LARGE;
  if (w > max_dim || h > max_dim || (uint64_t)w * h > max_area) goto out;

  wuffs_base__pixel_config__set(&ic.pixcfg, WUFFS_BASE__PIXEL_FORMAT__RGBA_NONPREMUL,
                                WUFFS_BASE__PIXEL_SUBSAMPLING__NONE, w, h);
  uint64_t n = (uint64_t)w * h;
  uint64_t wl = wuffs_base__image_decoder__workbuf_len(dec).max_incl;
  if (n > SIZE_MAX / 4 || n > (UINT64_MAX - WORKBUF_SLACK) / WORKBUF_PER_PIXEL ||
      wl > n * WORKBUF_PER_PIXEL + WORKBUF_SLACK)
    goto out;
  rc = ZINC_IMG_ALLOC;
  px = malloc((size_t)(n * 4));
  work = wl ? malloc((size_t)wl) : NULL;
  if (!px || (wl && !work)) goto out;

  rc = ZINC_IMG_DECODE;
  wuffs_base__pixel_buffer pb;
  st = wuffs_base__pixel_buffer__set_from_slice(&pb, &ic.pixcfg,
                                                wuffs_base__make_slice_u8(px, n * 4));
  if (!wuffs_base__status__is_ok(&st)) goto out;
  st = wuffs_base__image_decoder__decode_frame(
      dec, &pb, &src, WUFFS_BASE__PIXEL_BLEND__SRC, wuffs_base__make_slice_u8(work, wl), NULL);
  if (!wuffs_base__status__is_ok(&st)) goto out;

  for (uint64_t i = 0; i < n; i++) { /* RGBA -> RGB in place */
    px[i * 3] = px[i * 4];
    px[i * 3 + 1] = px[i * 4 + 1];
    px[i * 3 + 2] = px[i * 4 + 2];
  }
  *rgb = px;
  px = NULL;
  *w_out = w;
  *h_out = h;
  rc = ZINC_IMG_OK;
out:
  free(px);
  free(work);
  free(dec);
  return rc;
}
