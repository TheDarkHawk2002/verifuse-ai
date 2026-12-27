import { expect, test } from "@playwright/test";
import path from "node:path";

const SHOTS_DIR = path.resolve(__dirname, "../../docs/screenshots");

test("VeriFuse AI end-to-end showcase flows + portfolio screenshots", async ({ page }) => {
  await page.goto("/");

  // 1. Inspector loads first clean invoice demo cleanly (no HTTP 500!)
  await expect(page.getByText("VeriFuse AI", { exact: true })).toBeVisible();
  await expect(page.getByText("FREIGABE", { exact: true })).toBeVisible({ timeout: 20000 });
  await expect(page.getByText("Multimodal Logit-Fusion", { exact: true })).toBeVisible();

  // 2. Noisy CMR scan -> Grad-CAM + Multimodal Fusion screenshot
  await page.getByRole("button", { name: /Verrauschter CMR-Frachtbrief/i }).click();
  await expect(page.getByText("CMR-Frachtbrief", { exact: true })).toBeVisible({ timeout: 15000 });
  await page.waitForTimeout(350);
  await page.screenshot({ path: path.join(SHOTS_DIR, "01_xai_cmr_scan.png"), fullPage: false });

  // 3. Prompt-Injection attack demo -> SECURITY BLOCK + Stealth text revealed
  await page.getByRole("button", { name: /Cyber-Angriff/i }).click();
  await expect(page.getByText("SECURITY BLOCK", { exact: true }).first()).toBeVisible({ timeout: 15000 });
  await expect(page.getByText(/Entdeckte unsichtbare Textschicht/i)).toBeVisible();
  await page.waitForTimeout(350);
  await page.screenshot({ path: path.join(SHOTS_DIR, "02_security_prompt_injection.png"), fullPage: false });

  // 4. Fraud demo -> PRÜFUNG NÖTIG
  await page.getByRole("button", { name: /Betrugsversuch/i }).click();
  await expect(page.getByText("PRÜFUNG NÖTIG", { exact: true })).toBeVisible({ timeout: 15000 });

  // 5. Switch to Training Lab -> Ablation, External Real-World Benchmarks & Honest Limitations
  await page.getByRole("button", { name: /Training Lab/i }).click();
  await expect(page.getByText(/Ablation-Studie/i)).toBeVisible();
  await expect(page.getByText(/Externe Real-Daten-Benchmarks/i)).toBeVisible();
  await expect(page.getByText("AMD Radeon RX 6600", { exact: true })).toBeVisible();
  await page.waitForTimeout(900);
  await page.screenshot({ path: path.join(SHOTS_DIR, "03_training_ablation_lab.png"), fullPage: true });

  // 6. Switch to Eval & Red-Team -> All CI Gates Green + 60 cases
  await page.getByRole("button", { name: /Eval & Red-Team/i }).click();
  await expect(page.getByText("ALLE CI-GATES GRÜN")).toBeVisible({ timeout: 15000 });
  await expect(page.getByText(/60 Test- & Red-Team-Fälle/i)).toBeVisible();
  await page.waitForTimeout(350);
  await page.screenshot({ path: path.join(SHOTS_DIR, "04_eval_redteam_harness.png"), fullPage: false });
});
