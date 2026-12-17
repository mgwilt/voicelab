export const voices = ["caramel-2-female", "caramel-2-male"] as const;
export const tones = ["normal", "thinking", "happy", "excited", "serious", "shout"] as const;
export const schedules = ["cosine125_180", "cosine130_185", "linear120_185", "flat125"] as const;

export type Delivery =
  | { readonly stream: true; readonly best_of: 1 }
  | { readonly stream: false; readonly best_of: 1 | 2 | 3 | 4 };

export type Request = Delivery & {
  readonly text: string;
  readonly voice: typeof voices[number];
  readonly tone: typeof tones[number];
  readonly schedule: typeof schedules[number];
  readonly steps: number;
  readonly seed: number;
  readonly max_frames: number;
};
