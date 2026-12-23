/* WebGL2 float32 sky-raster renderer with automatic Canvas 2D fallback.
 *
 * Uploads the Float32Array once as a GL_R32F texture (GL_NEAREST) and applies
 * linear / sqrt / noise-anchored asinh transfer + 256×N RGBA8 LUT lookup on the
 * GPU in < 0.2 ms per frame, supporting 0 ms optimistic UV pan/zoom transforms.
 */

import {
  BETA_NOISELESS,
  buildColormapTextureRgba,
  renderFloat32ToImageData,
  type ColormapId,
  type DisplayScale,
} from "./colormaps";

export interface SkyRasterRenderParams {
  data: Float32Array;
  size: number;
  boxPx: number;
  dpr: number;
  scale: DisplayScale;
  colormap: ColormapId;
  sigma: number;
  uvOffsetX?: number;
  uvOffsetY?: number;
  uvScale?: number;
}

const VERT_SRC = `#version 300 es
layout(location = 0) in vec2 aPos;
out vec2 vQuadUv;
void main() {
  vQuadUv = vec2(aPos.x * 0.5 + 0.5, 0.5 - aPos.y * 0.5);
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;
precision highp sampler2D;

in vec2 vQuadUv;
out vec4 outColor;

uniform sampler2D uDataTex;
uniform sampler2D uLutTex;
uniform vec2 uUvOffset;
uniform float uUvScale;
uniform float uVmin;
uniform float uVmax;
uniform float uInvSpan;
uniform float uInvBeta;
uniform float uInvAsinhMax;
uniform int uStretch;
uniform float uLutV;

const vec4 BG_MATTE = vec4(0.0706, 0.0784, 0.0941, 1.0);

void main() {
  vec2 vUv = uUvOffset + vQuadUv * uUvScale;
  if (vUv.x < 0.0 || vUv.x > 1.0 || vUv.y < 0.0 || vUv.y > 1.0) {
    outColor = BG_MATTE;
    return;
  }
  float v = texture(uDataTex, vUv).r;
  if (isnan(v) || isinf(v)) {
    ivec2 px = ivec2(vUv * vec2(textureSize(uDataTex, 0)));
    bool stripe = (px.x + px.y) % 8 < 2;
    outColor = stripe ? vec4(39.0, 43.0, 50.0, 255.0) / 255.0 : BG_MATTE;
    return;
  }
  float t;
  if (!(uVmax > uVmin)) {
    t = v <= uVmin ? 0.0 : 1.0;
  } else if (uStretch == 0) {
    t = clamp((v - uVmin) * uInvSpan, 0.0, 1.0);
  } else if (uStretch == 1) {
    t = sqrt(clamp((v - uVmin) * uInvSpan, 0.0, 1.0));
  } else {
    float x = clamp(v, uVmin, uVmax) - uVmin;
    t = clamp(asinh(x * uInvBeta) * uInvAsinhMax, 0.0, 1.0);
  }
  float lutU = (0.5 + t * 255.0) / 256.0;
  outColor = texture(uLutTex, vec2(lutU, uLutV));
}
`;

interface GlResources {
  program: WebGLProgram;
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  dataTex: WebGLTexture;
  lutTex: WebGLTexture;
  uDataTex: WebGLUniformLocation | null;
  uLutTex: WebGLUniformLocation | null;
  uUvOffset: WebGLUniformLocation | null;
  uUvScale: WebGLUniformLocation | null;
  uVmin: WebGLUniformLocation | null;
  uVmax: WebGLUniformLocation | null;
  uInvSpan: WebGLUniformLocation | null;
  uInvBeta: WebGLUniformLocation | null;
  uInvAsinhMax: WebGLUniformLocation | null;
  uStretch: WebGLUniformLocation | null;
  uLutV: WebGLUniformLocation | null;
}

const LUT_ATLAS = buildColormapTextureRgba();
let webgl2ProbeResult: boolean | null = null;

function canUseWebGL2Shaders(): boolean {
  if (webgl2ProbeResult !== null) return webgl2ProbeResult;
  if (typeof document === "undefined") return false;
  try {
    const probe = document.createElement("canvas");
    probe.width = 1;
    probe.height = 1;
    const gl = probe.getContext("webgl2");
    if (!gl) {
      webgl2ProbeResult = false;
      return false;
    }
    if (gl.isContextLost()) {
      // Transient context loss; allow real canvas to attach contextrestored listener.
      return true;
    }
    const vs = gl.createShader(gl.VERTEX_SHADER);
    const fs = gl.createShader(gl.FRAGMENT_SHADER);
    const prog = gl.createProgram();
    let ok = false;
    if (vs && fs && prog) {
      gl.shaderSource(vs, VERT_SRC);
      gl.compileShader(vs);
      gl.shaderSource(fs, FRAG_SRC);
      gl.compileShader(fs);
      if (gl.getShaderParameter(vs, gl.COMPILE_STATUS) && gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
        gl.attachShader(prog, vs);
        gl.attachShader(prog, fs);
        gl.linkProgram(prog);
        ok = Boolean(gl.getProgramParameter(prog, gl.LINK_STATUS));
      }
    }
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    if (prog) gl.deleteProgram(prog);
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    webgl2ProbeResult = ok;
    return ok;
  } catch {
    webgl2ProbeResult = false;
    return false;
  }
}

export class SkyRasterRenderer {
  private readonly canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private res: GlResources | null = null;
  private contextLost = false;
  private uploadedData: Float32Array | null = null;
  private uploadedSize = 0;
  private lastParams: SkyRasterRenderParams | null = null;

  // 2D fallback state (used only when WebGL2 is unavailable on this platform)
  private ctx2d: CanvasRenderingContext2D | null = null;
  private offCanvas: HTMLCanvasElement | null = null;
  private offImg: ImageData | undefined = undefined;

  private readonly onContextLost = (e: Event) => {
    e.preventDefault();
    this.contextLost = true;
    this.res = null;
    this.uploadedData = null;
    this.uploadedSize = 0;
  };

  private readonly onContextRestored = () => {
    this.contextLost = false;
    if (this.gl && this.initGlResources(this.gl) && this.lastParams) {
      this.render(this.lastParams);
    }
  };

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    canvas.addEventListener("webglcontextlost", this.onContextLost);
    canvas.addEventListener("webglcontextrestored", this.onContextRestored);

    let gl: WebGL2RenderingContext | null = null;
    if (canUseWebGL2Shaders()) {
      try {
        gl = canvas.getContext("webgl2", {
          alpha: false,
          antialias: false,
          depth: false,
          stencil: false,
          preserveDrawingBuffer: true,
        });
      } catch {
        gl = null;
      }
    }

    if (gl) {
      this.gl = gl;
      if (gl.isContextLost()) {
        this.contextLost = true;
      } else if (!this.initGlResources(gl)) {
        this.gl = null;
      }
    }
    if (!this.gl) {
      this.ctx2d = canvas.getContext("2d");
    }
  }

  private compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader | null {
    const sh = gl.createShader(type);
    if (!sh) return null;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  }

  private initGlResources(gl: WebGL2RenderingContext): boolean {
    const vs = this.compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = this.compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) {
      if (vs) gl.deleteShader(vs);
      if (fs) gl.deleteShader(fs);
      return false;
    }
    const program = gl.createProgram();
    if (!program) {
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      return false;
    }
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      gl.deleteProgram(program);
      return false;
    }

    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    const dataTex = gl.createTexture();
    const lutTex = gl.createTexture();
    if (!vao || !vbo || !dataTex || !lutTex) {
      gl.deleteProgram(program);
      if (vao) gl.deleteVertexArray(vao);
      if (vbo) gl.deleteBuffer(vbo);
      if (dataTex) gl.deleteTexture(dataTex);
      if (lutTex) gl.deleteTexture(lutTex);
      return false;
    }

    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      gl.STATIC_DRAW,
    );
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, lutTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA8,
      LUT_ATLAS.width,
      LUT_ATLAS.height,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      LUT_ATLAS.rgba,
    );

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, dataTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.res = {
      program,
      vao,
      vbo,
      dataTex,
      lutTex,
      uDataTex: gl.getUniformLocation(program, "uDataTex"),
      uLutTex: gl.getUniformLocation(program, "uLutTex"),
      uUvOffset: gl.getUniformLocation(program, "uUvOffset"),
      uUvScale: gl.getUniformLocation(program, "uUvScale"),
      uVmin: gl.getUniformLocation(program, "uVmin"),
      uVmax: gl.getUniformLocation(program, "uVmax"),
      uInvSpan: gl.getUniformLocation(program, "uInvSpan"),
      uInvBeta: gl.getUniformLocation(program, "uInvBeta"),
      uInvAsinhMax: gl.getUniformLocation(program, "uInvAsinhMax"),
      uStretch: gl.getUniformLocation(program, "uStretch"),
      uLutV: gl.getUniformLocation(program, "uLutV"),
    };
    this.uploadedData = null;
    this.uploadedSize = 0;
    return true;
  }

  render(params: SkyRasterRenderParams): void {
    this.lastParams = params;
    const {
      data,
      size,
      boxPx,
      dpr,
      scale,
      colormap,
      sigma,
      uvOffsetX = 0,
      uvOffsetY = 0,
      uvScale = 1,
    } = params;
    if (!(size > 0) || !(boxPx > 0)) return;

    const targetW = Math.max(1, Math.round(boxPx * dpr));
    const targetH = Math.max(1, Math.round(boxPx * dpr));
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }

    const gl = this.gl;
    const res = this.res;
    if (gl && res && !this.contextLost) {
      gl.viewport(0, 0, targetW, targetH);
      gl.useProgram(res.program);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, res.dataTex);
      if (this.uploadedData !== data || this.uploadedSize !== size) {
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, size, size, 0, gl.RED, gl.FLOAT, data);
        this.uploadedData = data;
        this.uploadedSize = size;
      }

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, res.lutTex);

      const span = Math.max(scale.vmax - scale.vmin, 1e-30);
      const beta = scale.beta > 0 ? scale.beta : span * BETA_NOISELESS;
      const invBeta = 1 / beta;
      const asinhMax = Math.asinh(span * invBeta);
      const stretchId = scale.stretch === "linear" ? 0 : scale.stretch === "sqrt" ? 1 : 2;
      const lutV = (LUT_ATLAS.rowOf(colormap) + 0.5) / LUT_ATLAS.height;

      gl.uniform1i(res.uDataTex, 0);
      gl.uniform1i(res.uLutTex, 1);
      gl.uniform2f(res.uUvOffset, uvOffsetX, uvOffsetY);
      gl.uniform1f(res.uUvScale, uvScale);
      gl.uniform1f(res.uVmin, scale.vmin);
      gl.uniform1f(res.uVmax, scale.vmax);
      gl.uniform1f(res.uInvSpan, 1 / span);
      gl.uniform1f(res.uInvBeta, invBeta);
      gl.uniform1f(res.uInvAsinhMax, asinhMax > 0 ? 1 / asinhMax : 0);
      gl.uniform1i(res.uStretch, stretchId);
      gl.uniform1f(res.uLutV, lutV);

      gl.bindVertexArray(res.vao);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.bindVertexArray(null);
      return;
    }

    // 2D fallback when WebGL2 is unavailable
    const ctx = this.ctx2d;
    if (!ctx) return;
    if (!this.offCanvas) this.offCanvas = document.createElement("canvas");
    if (this.offCanvas.width !== size || this.offCanvas.height !== size) {
      this.offCanvas.width = size;
      this.offCanvas.height = size;
    }
    const octx = this.offCanvas.getContext("2d");
    if (!octx) return;
    this.offImg = renderFloat32ToImageData(data, size, scale, colormap, sigma, this.offImg);
    octx.putImageData(this.offImg, 0, 0);

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#121418";
    ctx.fillRect(0, 0, boxPx, boxPx);
    ctx.imageSmoothingEnabled = false;
    const safeScale = uvScale > 0 ? uvScale : 1;
    const drawSide = boxPx / safeScale;
    const tx = -(uvOffsetX / safeScale) * boxPx;
    const ty = -(uvOffsetY / safeScale) * boxPx;
    ctx.drawImage(this.offCanvas, tx, ty, drawSide, drawSide);
  }

  /** Blank the canvas: there is no preview for the current plan. (Setting a WebGL canvas to the
   * size it already has keeps its last image, so it is painted over.) */
  clear(boxPx: number, dpr: number): void {
    this.lastParams = null;
    const side = Math.max(1, Math.round(boxPx * dpr));
    if (this.canvas.width !== side || this.canvas.height !== side) {
      this.canvas.width = side;
      this.canvas.height = side;
    }
    if (this.gl) {
      if (this.contextLost) return;
      this.gl.clearColor(0x12 / 255, 0x14 / 255, 0x18 / 255, 1); // .sky-canvas-wrap background
      this.gl.clear(this.gl.COLOR_BUFFER_BIT);
      return;
    }
    const ctx = this.ctx2d;
    if (!ctx) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#121418";
    ctx.fillRect(0, 0, side, side);
  }

  dispose(): void {
    this.canvas.removeEventListener("webglcontextlost", this.onContextLost);
    this.canvas.removeEventListener("webglcontextrestored", this.onContextRestored);
    const gl = this.gl;
    const res = this.res;
    if (gl && res && !this.contextLost) {
      gl.deleteTexture(res.dataTex);
      gl.deleteTexture(res.lutTex);
      gl.deleteBuffer(res.vbo);
      gl.deleteVertexArray(res.vao);
      gl.deleteProgram(res.program);
    }
    this.res = null;
    this.gl = null;
    this.uploadedData = null;
    this.lastParams = null;
    this.offCanvas = null;
    this.offImg = undefined;
  }
}
