/* stb_image v2.34 (Sean Barrett; MIT or public domain, see the end of stb_image.h): PNG and
 * JPEG from memory only, for images sent to the server; more than 8192 px a side is refused. */
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STBI_MAX_DIMENSIONS 8192
#include "stb_image.h"
