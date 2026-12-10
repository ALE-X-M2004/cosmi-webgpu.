export class Vec3D {
  constructor(x = 0, y = 0, z = 0) {
    this.x = x;
    this.y = y;
    this.z = z;
  }

  set(x, y, z) {
    this.x = x; this.y = y; this.z = z;
    return this;
  }

  copy(v) {
    this.x = v.x; this.y = v.y; this.z = v.z;
    return this;
  }

  distanceTo(v) {
    return Math.hypot(this.x - v.x, this.y - v.y, this.z - v.z);
  }
}

export class FloatingOrigin {
  constructor() {
    this.cameraPos = new Vec3D();
    this.bodies = new Map();
  }

  register(body) {
    this.bodies.set(body.id, body);
    return body;
  }

  get(id) {
    return this.bodies.get(id);
  }

  // Called once per frame after cameraPos updates:
  // GPU camera stays pinned at (0, 0, 0); every object shifts relative to it.
  sync() {
    const cx = this.cameraPos.x;
    const cy = this.cameraPos.y;
    const cz = this.cameraPos.z;

    for (const body of this.bodies.values()) {
      body.group.position.set(
        body.pos.x - cx,
        body.pos.y - cy,
        body.pos.z - cz
      );
    }
  }
}
