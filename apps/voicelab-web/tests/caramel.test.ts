import { expect, test } from "bun:test";
import { createPanel } from "../frontend/models/panels.js";
import type { ControlPanel } from "../frontend/components/panel.js";

function panel(): ControlPanel {
  return createPanel({
    id: "caramel", label: "Caramel 2", description: "English", backend: "MLX",
    endpoint: "/api/caramel/session", outputSampleRate: 48000, kind: "synthesis",
    conversationModes: ["cascade"], available: true, reason: null,
  });
}

function field(panel: ControlPanel, title: string): HTMLLabelElement {
  const match = [...panel.element.querySelectorAll("label")].find(label =>
    label.querySelector(".field-label")?.textContent?.startsWith(title));
  if (match === undefined) throw new Error(`Missing ${title}`);
  return match;
}

function choose(panel: ControlPanel, title: string, value: string): void {
  const control = field(panel, title).querySelector("select");
  if (control === null) throw new Error(`Missing ${title} selector`);
  control.value = value;
}

test("Caramel keeps direct and call defaults distinct and preserves later overrides", async () => {
  const view = panel();
  try {
    expect(await view.conversationConfig?.()).toMatchObject({
      stream: false, best_of: 4, steps: 16, tone: "normal", voice: "caramel-2-female",
      schedule: "cosine125_180", seed: 697, max_frames: 4096,
    });
    view.prepareConversation?.("cascade");
    expect(field(view, "Text to speak").hidden).toBe(true);
    expect(await view.conversationConfig?.()).toMatchObject({ stream: true, best_of: 1, steps: 7 });
    choose(view, "Delivery", "Best of 2");
    choose(view, "Voice", "caramel-2-male");
    choose(view, "Tone", "thinking");
    choose(view, "Guidance schedule", "flat125");
    view.prepareConversation?.("cascade");
    view.setDisabled(true);
    for (const control of view.element.querySelectorAll("select, input, textarea")) {
      expect(control.hasAttribute("disabled")).toBe(true);
    }
    view.setDisabled(false);
    expect(await view.conversationConfig?.()).toMatchObject({
      stream: false, best_of: 2, steps: 16, voice: "caramel-2-male", tone: "thinking", schedule: "flat125",
    });
  } finally { view.dispose(); }
});

test("Caramel passes pause tags and enforces valid custom flow steps", async () => {
  const view = panel();
  try {
    const text = field(view, "Text to speak").querySelector("textarea");
    const steps = field(view, "Flow steps").querySelector("input");
    if (steps === null || text === null || view.conversationConfig === undefined) throw new Error("Missing Caramel controls");
    text.value = "Wait. <p:900> Ready?";
    steps.value = "10";
    choose(view, "Delivery", "Stream one take");
    expect(await view.conversationConfig()).toMatchObject({
      text: text.value, stream: true, steps: 10, best_of: 1,
    });
    steps.value = "1";
    await expect(view.conversationConfig()).rejects.toThrow();
    steps.value = "";
    choose(view, "Delivery", "One mastered take");
    expect(await view.conversationConfig()).toMatchObject({ stream: false, steps: 16, best_of: 1 });
    text.value = "  ";
    await expect(view.conversationConfig()).rejects.toThrow();
  } finally { view.dispose(); }
});
