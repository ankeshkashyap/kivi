import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { useTheme } from '../hooks/useTheme';

const PARTICLE_COUNT = 90_000;

// Center-stage monumental scale: normalized sculpture height (~104% of hero height at camera z=5.2)
const SCULPTURE_TARGET_HEIGHT = 4.15;
const SCULPTURE_OFFSET_X = 0.0;
const SCULPTURE_OFFSET_Y = 0.02;
const SCULPTURE_DEPTH = 0.34;

// Modular fluid sand-wake physics parameters
const PHYSICS_CONFIG = {
  brushRadius: 0.44, // ~11% of sculpture width for a surgical stroke
  tangentialWakeWeight: 0.55,
  lateralPartWeight: 0.3,
  curlWeight: 0.15,
  strokeGain: 1.15,
  hoverDriftGain: 0.024,
  zLiftStrength: 0.18,
  curlFrequency: 9.5,
  stiffnessMin: 0.018,
  stiffnessRange: 0.034, // 0.018 .. 0.052
  dampingMin: 0.89,
  dampingRange: 0.05, // 0.89 .. 0.94
  maxSubSteps: 6,
};

// Strict 3-color triad palette (Dark Obsidian vs Archival Paper)
const ICE_CYAN = { r: 196 / 255, g: 249 / 255, b: 251 / 255 }; // #C4F9FB
const ELECTRIC_CYAN = { r: 26 / 255, g: 225 / 255, b: 232 / 255 }; // #1AE1E8
const CREST_CYAN = new THREE.Color('#E0FCFD');
const EMBER_VERMILION = new THREE.Color('#F25C2A');

const LIGHT_CHARCOAL = { r: 28 / 255, g: 31 / 255, b: 36 / 255 }; // #1C1F24
const LIGHT_TEAL = { r: 10 / 255, g: 122 / 255, b: 130 / 255 }; // #0A7A82
const LIGHT_CREST_TEAL = new THREE.Color('#0E9AA4');
const LIGHT_VERMILION = new THREE.Color('#D9481A');

const VERTEX_SHADER = /* glsl */ `
  attribute vec3 aBaseColor;
  attribute float aSize;
  attribute float aEnergy;

  uniform float uPixelRatio;
  uniform vec3 uCrestColor;
  uniform vec3 uEmberColor;

  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mvPosition;

    float depthScale = 5.2 / max(1.0, -mvPosition.z);
    float crestBoost = 1.0 + clamp(aEnergy, 0.0, 1.0) * 0.48;
    gl_PointSize = aSize * uPixelRatio * crestBoost * depthScale;

    float crestMix = smoothstep(0.06, 0.58, aEnergy);
    float emberMix = smoothstep(0.62, 1.0, aEnergy) * 0.72;

    vec3 col = mix(aBaseColor, uCrestColor, crestMix);
    col = mix(col, uEmberColor, emberMix);

    vColor = col;
    vAlpha = mix(0.78, 1.0, clamp(aEnergy * 1.2, 0.0, 1.0));
  }
`;

const FRAGMENT_SHADER = /* glsl */ `
  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    vec2 centered = gl_PointCoord - vec2(0.5);
    float dist = length(centered) * 2.0;
    if (dist > 1.0) discard;

    float falloff = pow(1.0 - dist, 1.25);
    gl_FragColor = vec4(vColor, vAlpha * falloff);
  }
`;

interface WakeStroke {
  x: number;
  y: number;
  dirX: number;
  dirY: number;
  perpX: number;
  perpY: number;
  speed: number;
}

function stepParticleSandWake(
  index: number,
  positions: Float32Array,
  origins: Float32Array,
  velocities: Float32Array,
  energies: Float32Array,
  stiffnesses: Float32Array,
  dampings: Float32Array,
  phases: Float32Array,
  strokes: WakeStroke[],
  strokeCount: number,
  time: number,
) {
  const base = index * 3;
  let px = positions[base];
  let py = positions[base + 1];
  let pz = positions[base + 2];

  let vx = velocities[base];
  let vy = velocities[base + 1];
  let vz = velocities[base + 2];

  const radius = PHYSICS_CONFIG.brushRadius;
  const radiusSq = radius * radius;
  const phase = phases[index];

  if (strokeCount > 0) {
    const stepScale = 1 / strokeCount;
    for (let s = 0; s < strokeCount; s += 1) {
      const st = strokes[s];
      const dx = px - st.x;
      const dy = py - st.y;
      const distSq = dx * dx + dy * dy;

      if (distSq < radiusSq) {
        const dist = Math.sqrt(distSq) || 0.0001;
        const t = 1 - dist / radius;
        const falloff = t * t * (3 - 2 * t); // smoothstep envelope

        const forceMag =
          (st.speed * PHYSICS_CONFIG.strokeGain + PHYSICS_CONFIG.hoverDriftGain) *
          falloff *
          stepScale;

        // 1. Tangential / directional wake drag (~55%)
        const wakeX = st.dirX * PHYSICS_CONFIG.tangentialWakeWeight;
        const wakeY = st.dirY * PHYSICS_CONFIG.tangentialWakeWeight;

        // 2. Tight lateral parting (~30%) creating luminous curving side ridges
        const signedSide = dx * st.perpX + dy * st.perpY >= 0 ? 1 : -1;
        const partX = st.perpX * signedSide * PHYSICS_CONFIG.lateralPartWeight;
        const partY = st.perpY * signedSide * PHYSICS_CONFIG.lateralPartWeight;

        // 3. Deterministic curl/swirl (~15%) + subtle Z-lift
        const swirlAngle =
          phase +
          px * PHYSICS_CONFIG.curlFrequency -
          py * PHYSICS_CONFIG.curlFrequency +
          time * 1.4;
        const curlX = Math.cos(swirlAngle) * PHYSICS_CONFIG.curlWeight;
        const curlY = Math.sin(swirlAngle) * PHYSICS_CONFIG.curlWeight;

        vx += (wakeX + partX + curlX) * forceMag;
        vy += (wakeY + partY + curlY) * forceMag;
        vz +=
          (0.35 + 0.65 * Math.sin(swirlAngle)) *
          forceMag *
          PHYSICS_CONFIG.zLiftStrength;
      }
    }
  }

  const stiffness = stiffnesses[index];
  const damping = dampings[index];

  vx = (vx + (origins[base] - px) * stiffness) * damping;
  vy = (vy + (origins[base + 1] - py) * stiffness) * damping;
  vz = (vz + (origins[base + 2] - pz) * stiffness) * damping;

  px += vx;
  py += vy;
  pz += vz;

  positions[base] = px;
  positions[base + 1] = py;
  positions[base + 2] = pz;

  velocities[base] = vx;
  velocities[base + 1] = vy;
  velocities[base + 2] = vz;

  const dispX = px - origins[base];
  const dispY = py - origins[base + 1];
  const dispZ = pz - origins[base + 2];
  const disp = Math.sqrt(dispX * dispX + dispY * dispY + dispZ * dispZ);
  const vel = Math.sqrt(vx * vx + vy * vy + vz * vz);
  const targetEnergy = Math.min(1, disp * 2.1 + vel * 12.0);
  energies[index] = energies[index] * 0.78 + targetEnergy * 0.22;
}

interface ParticleLogoCanvasProps {
  logoSrc?: string;
  className?: string;
}

export function ParticleLogoCanvas({
  logoSrc = '/logo.png',
  className = '',
}: ParticleLogoCanvasProps) {
  const { theme } = useTheme();
  const themeRef = useRef(theme);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [fallback, setFallback] = useState(false);

  const liveThemeTargetRef = useRef<{
    colorAttr: THREE.BufferAttribute;
    baseColors: Float32Array;
    isPrimaryArm: Uint8Array;
    luminances: Float32Array;
    material: THREE.ShaderMaterial;
    renderOnce: () => void;
  } | null>(null);

  useEffect(() => {
    themeRef.current = theme;
    const target = liveThemeTargetRef.current;
    if (!target) return;

    const isLight = theme === 'light';
    const primary = isLight ? LIGHT_TEAL : ELECTRIC_CYAN;
    const secondary = isLight ? LIGHT_CHARCOAL : ICE_CYAN;
    const { baseColors, isPrimaryArm, luminances, colorAttr, material, renderOnce } =
      target;

    for (let i = 0; i < PARTICLE_COUNT; i += 1) {
      const tint = isPrimaryArm[i] ? primary : secondary;
      const lum = luminances[i];
      const base = i * 3;
      baseColors[base] = Math.min(1, tint.r * lum);
      baseColors[base + 1] = Math.min(1, tint.g * lum);
      baseColors[base + 2] = Math.min(1, tint.b * lum);
    }
    colorAttr.needsUpdate = true;
    material.uniforms.uCrestColor.value = isLight ? LIGHT_CREST_TEAL : CREST_CYAN;
    material.uniforms.uEmberColor.value = isLight ? LIGHT_VERMILION : EMBER_VERMILION;
    material.blending = isLight ? THREE.NormalBlending : THREE.AdditiveBlending;
    material.needsUpdate = true;
    renderOnce();
  }, [theme]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let disposed = false;
    let rafId: number | null = null;
    let renderer: THREE.WebGLRenderer | null = null;
    let geometry: THREE.BufferGeometry | null = null;
    let material: THREE.ShaderMaterial | null = null;
    let resizeObserver: ResizeObserver | null = null;
    let removeListeners: (() => void) | null = null;

    const reducedMotion = window.matchMedia(
      '(prefers-reduced-motion: reduce)',
    ).matches;

    const img = new Image();
    img.crossOrigin = 'anonymous';

    img.onerror = () => {
      if (!disposed) {
        setFallback(true);
      }
    };

    img.onload = () => {
      if (disposed) return;

      const sampleCanvas = document.createElement('canvas');
      const w = img.naturalWidth || 512;
      const h = img.naturalHeight || 512;
      sampleCanvas.width = w;
      sampleCanvas.height = h;
      const ctx = sampleCanvas.getContext('2d');
      if (!ctx) {
        setFallback(true);
        return;
      }

      ctx.drawImage(img, 0, 0, w, h);
      const imageData = ctx.getImageData(0, 0, w, h).data;

      const opaquePixels: number[] = [];
      let minPx = w;
      let maxPx = 0;
      let minPy = h;
      let maxPy = 0;

      for (let i = 0; i < w * h; i += 1) {
        if (imageData[i * 4 + 3] > 128) {
          opaquePixels.push(i);
          const x = i % w;
          const y = Math.floor(i / w);
          if (x < minPx) minPx = x;
          if (x > maxPx) maxPx = x;
          if (y < minPy) minPy = y;
          if (y > maxPy) maxPy = y;
        }
      }

      if (opaquePixels.length === 0) {
        setFallback(true);
        return;
      }

      try {
        renderer = new THREE.WebGLRenderer({
          antialias: true,
          alpha: true,
          powerPreference: 'high-performance',
        });
      } catch {
        setFallback(true);
        return;
      }

      const pixelRatio = Math.min(window.devicePixelRatio || 1, 1.5);
      const width = container.clientWidth || 1280;
      const height = container.clientHeight || 760;
      renderer.setPixelRatio(pixelRatio);
      renderer.setSize(width, height, false);
      renderer.setClearColor(0x000000, 0);
      renderer.domElement.style.width = '100%';
      renderer.domElement.style.height = '100%';
      renderer.domElement.style.display = 'block';
      container.appendChild(renderer.domElement);

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
      camera.position.set(0, 0, 5.2);

      const positions = new Float32Array(PARTICLE_COUNT * 3);
      const origins = new Float32Array(PARTICLE_COUNT * 3);
      const velocities = new Float32Array(PARTICLE_COUNT * 3);
      const baseColors = new Float32Array(PARTICLE_COUNT * 3);
      const isPrimaryArmArr = new Uint8Array(PARTICLE_COUNT);
      const luminances = new Float32Array(PARTICLE_COUNT);
      const sizes = new Float32Array(PARTICLE_COUNT);
      const energies = new Float32Array(PARTICLE_COUNT);
      const stiffnesses = new Float32Array(PARTICLE_COUNT);
      const dampings = new Float32Array(PARTICLE_COUNT);
      const phases = new Float32Array(PARTICLE_COUNT);

      const glyphCenterX = (minPx + maxPx) * 0.5;
      const glyphCenterY = (minPy + maxPy) * 0.5;
      const glyphHeight = Math.max(1, maxPy - minPy);
      const worldPerPx = SCULPTURE_TARGET_HEIGHT / glyphHeight;

      for (let i = 0; i < PARTICLE_COUNT; i += 1) {
        const pxIdx =
          opaquePixels[Math.floor(Math.random() * opaquePixels.length)];
        const px = pxIdx % w;
        const py = Math.floor(pxIdx / w);

        const ox =
          (px + (Math.random() - 0.5) - glyphCenterX) * worldPerPx +
          SCULPTURE_OFFSET_X;
        const oy =
          (glyphCenterY - (py + (Math.random() - 0.5))) * worldPerPx +
          SCULPTURE_OFFSET_Y;
        const oz = (Math.random() - 0.5) * SCULPTURE_DEPTH;

        const base = i * 3;
        positions[base] = ox;
        positions[base + 1] = oy;
        positions[base + 2] = oz;

        origins[base] = ox;
        origins[base + 1] = oy;
        origins[base + 2] = oz;

        // Sculptural shading with subtle per-particle luminance variation
        const cBase = pxIdx * 4;
        const srcR = imageData[cBase];
        const srcB = imageData[cBase + 2];
        const isPrimaryArm = srcB - srcR > 25;
        const isLightInit = themeRef.current === 'light';
        const tint = isPrimaryArm
          ? isLightInit
            ? LIGHT_TEAL
            : ELECTRIC_CYAN
          : isLightInit
            ? LIGHT_CHARCOAL
            : ICE_CYAN;
        const lum = 0.82 + Math.random() * 0.24;
        isPrimaryArmArr[i] = isPrimaryArm ? 1 : 0;
        luminances[i] = lum;

        baseColors[base] = Math.min(1, tint.r * lum);
        baseColors[base + 1] = Math.min(1, tint.g * lum);
        baseColors[base + 2] = Math.min(1, tint.b * lum);

        sizes[i] = 1.25 + Math.random() * 1.35;
        stiffnesses[i] =
          PHYSICS_CONFIG.stiffnessMin +
          Math.random() * PHYSICS_CONFIG.stiffnessRange;
        dampings[i] =
          PHYSICS_CONFIG.dampingMin +
          Math.random() * PHYSICS_CONFIG.dampingRange;
        phases[i] = Math.random() * Math.PI * 2;
      }

      geometry = new THREE.BufferGeometry();
      const positionAttr = new THREE.BufferAttribute(positions, 3);
      const colorAttr = new THREE.BufferAttribute(baseColors, 3);
      const energyAttr = new THREE.BufferAttribute(energies, 1);
      geometry.setAttribute('position', positionAttr);
      geometry.setAttribute('aBaseColor', colorAttr);
      geometry.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
      geometry.setAttribute('aEnergy', energyAttr);

      const isLightNow = themeRef.current === 'light';
      material = new THREE.ShaderMaterial({
        vertexShader: VERTEX_SHADER,
        fragmentShader: FRAGMENT_SHADER,
        uniforms: {
          uPixelRatio: { value: pixelRatio },
          uCrestColor: { value: isLightNow ? LIGHT_CREST_TEAL : CREST_CYAN },
          uEmberColor: { value: isLightNow ? LIGHT_VERMILION : EMBER_VERMILION },
        },
        blending: isLightNow ? THREE.NormalBlending : THREE.AdditiveBlending,
        depthWrite: false,
        transparent: true,
      });

      const points = new THREE.Points(geometry, material);
      scene.add(points);

      const raycaster = new THREE.Raycaster();
      const logoPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
      const pointerNdc = new THREE.Vector2();
      const hitPoint = new THREE.Vector3();
      let pointerActive = false;
      let hasPrevHit = false;
      let prevHitX = 0;
      let prevHitY = 0;
      let lastMoveDirX = 1;
      let lastMoveDirY = 0;
      let simTime = 0;

      const strokes: WakeStroke[] = Array.from(
        { length: PHYSICS_CONFIG.maxSubSteps },
        () => ({
          x: 0,
          y: 0,
          dirX: 1,
          dirY: 0,
          perpX: 0,
          perpY: 1,
          speed: 0,
        }),
      );

      const domEl = renderer.domElement;

      const onPointerMove = (e: PointerEvent) => {
        const rect = domEl.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) return;
        const inside =
          e.clientX >= rect.left &&
          e.clientX <= rect.right &&
          e.clientY >= rect.top &&
          e.clientY <= rect.bottom;
        if (!inside) {
          pointerActive = false;
          hasPrevHit = false;
          return;
        }
        pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointerNdc, camera);
        if (raycaster.ray.intersectPlane(logoPlane, hitPoint)) {
          pointerActive = true;
        }
      };

      const onPointerLeave = () => {
        pointerActive = false;
        hasPrevHit = false;
      };

      const renderFrame = () => {
        if (!renderer || disposed) return;
        renderer.render(scene, camera);
      };

      liveThemeTargetRef.current = {
        colorAttr,
        baseColors,
        isPrimaryArm: isPrimaryArmArr,
        luminances,
        material,
        renderOnce: renderFrame,
      };

      const tick = () => {
        if (disposed || document.hidden || reducedMotion) {
          rafId = null;
          return;
        }

        simTime += 0.016;
        let strokeCount = 0;

        if (pointerActive) {
          const currX = hitPoint.x;
          const currY = hitPoint.y;

          if (!hasPrevHit) {
            prevHitX = currX;
            prevHitY = currY;
            hasPrevHit = true;
          }

          const moveX = currX - prevHitX;
          const moveY = currY - prevHitY;
          const strokeDist = Math.sqrt(moveX * moveX + moveY * moveY);

          if (strokeDist > 0.002) {
            lastMoveDirX = moveX / strokeDist;
            lastMoveDirY = moveY / strokeDist;
          }

          const perpX = -lastMoveDirY;
          const perpY = lastMoveDirX;
          const speed = Math.min(0.65, strokeDist);

          strokeCount = Math.min(
            PHYSICS_CONFIG.maxSubSteps,
            Math.max(1, Math.ceil(strokeDist / (PHYSICS_CONFIG.brushRadius * 0.4))),
          );

          for (let s = 0; s < strokeCount; s += 1) {
            const frac = (s + 1) / strokeCount;
            const slot = strokes[s];
            slot.x = prevHitX + moveX * frac;
            slot.y = prevHitY + moveY * frac;
            slot.dirX = lastMoveDirX;
            slot.dirY = lastMoveDirY;
            slot.perpX = perpX;
            slot.perpY = perpY;
            slot.speed = speed;
          }

          prevHitX = currX;
          prevHitY = currY;
        }

        for (let i = 0; i < PARTICLE_COUNT; i += 1) {
          stepParticleSandWake(
            i,
            positions,
            origins,
            velocities,
            energies,
            stiffnesses,
            dampings,
            phases,
            strokes,
            strokeCount,
            simTime,
          );
        }

        positionAttr.needsUpdate = true;
        energyAttr.needsUpdate = true;
        renderFrame();
        rafId = window.requestAnimationFrame(tick);
      };

      const startLoop = () => {
        if (reducedMotion) {
          renderFrame();
          return;
        }
        if (rafId === null && !document.hidden && !disposed) {
          rafId = window.requestAnimationFrame(tick);
        }
      };

      const onVisibilityChange = () => {
        if (document.hidden && rafId !== null) {
          window.cancelAnimationFrame(rafId);
          rafId = null;
        } else if (!document.hidden) {
          startLoop();
        }
      };

      resizeObserver = new ResizeObserver((entries) => {
        if (!renderer || disposed) return;
        const entry = entries[0];
        if (!entry) return;
        const nextW = Math.max(1, Math.floor(entry.contentRect.width));
        const nextH = Math.max(1, Math.floor(entry.contentRect.height));
        camera.aspect = nextW / nextH;
        camera.updateProjectionMatrix();
        renderer.setSize(nextW, nextH, false);
        renderFrame();
      });
      resizeObserver.observe(container);

      window.addEventListener('pointermove', onPointerMove, { passive: true });
      document.addEventListener('pointerleave', onPointerLeave);
      window.addEventListener('blur', onPointerLeave);
      document.addEventListener('visibilitychange', onVisibilityChange);

      removeListeners = () => {
        window.removeEventListener('pointermove', onPointerMove);
        document.removeEventListener('pointerleave', onPointerLeave);
        window.removeEventListener('blur', onPointerLeave);
        document.removeEventListener('visibilitychange', onVisibilityChange);
      };

      startLoop();
    };

    img.src = logoSrc;

    return () => {
      disposed = true;
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
      }
      if (resizeObserver) {
        resizeObserver.disconnect();
      }
      if (removeListeners) {
        removeListeners();
      }
      if (geometry) {
        geometry.dispose();
      }
      if (material) {
        material.dispose();
      }
      if (renderer) {
        renderer.dispose();
        renderer.domElement.remove();
      }
    };
  }, [logoSrc]);

  if (fallback) {
    return (
      <div
        className={`pointer-events-none absolute inset-0 flex items-center justify-center overflow-hidden ${className}`}
        aria-label="Kivi geometric mark"
      >
        <img
          src={logoSrc}
          alt="Kivi mark"
          className="h-[88%] w-auto max-w-none object-contain opacity-90 select-none"
        />
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      className={`pointer-events-none absolute inset-0 overflow-hidden select-none touch-none ${className}`}
      aria-label="Interactive 3D Kivi particle sculpture"
    />
  );
}
