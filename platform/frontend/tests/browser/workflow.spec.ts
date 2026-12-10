import { test, expect } from "@playwright/test";
import { readFileSync, mkdirSync } from "node:fs";
import path from "node:path";

test("real PKCE login, repository and pending scan workflow, responsive UI and logout", async ({
  page,
  context,
}) => {
  const secrets = Object.fromEntries(
    readFileSync(path.resolve("../infrastructure/docker/.env"), "utf8")
      .split(/\r?\n/)
      .filter((line) => line.includes("=") && !line.startsWith("#"))
      .map((line) => {
        const index = line.indexOf("=");
        return [line.slice(0, index), line.slice(index + 1)];
      }),
  );
  await page.goto("/overview");
  await expect(page).toHaveURL(/\/login/);
  await page.getByRole("link", { name: "Continue with Keycloak" }).click();
  try {
    await page.locator("#username").fill("alice");
    await page.locator("#password").fill(secrets.DEV_ALICE_PASSWORD);
    await page.locator("#kc-login").click();
    await page.waitForURL("**/overview", { timeout: 30000 });
  } catch {
    throw new Error(
      "Synthetic browser sign-in failed; credential details suppressed",
    );
  }
  await expect(
    page.getByRole("heading", { name: "A clear view of every change." }),
  ).toBeVisible();
  const name = "Browser QA " + Date.now();
  await page.getByRole("link", { name: "Organizations", exact: true }).click();
  await page
    .getByRole("button", { name: "Create organization", exact: true })
    .click();
  let dialog = page.getByRole("dialog");
  await dialog.getByLabel("Organization name").fill(name);
  await dialog.getByLabel("Workspace slug").fill("browser-" + Date.now());
  await dialog
    .getByRole("button", { name: "Create organization", exact: true })
    .click();
  await expect(dialog).not.toBeVisible();
  await page.getByLabel("Select organization").selectOption({ label: name });
  await expect(
    page.getByRole("heading", { name: "A clear view of every change." }),
  ).toBeVisible();
  await page.getByRole("link", { name: "Repositories", exact: true }).click();
  await page
    .getByRole("button", { name: "Register repository", exact: true })
    .first()
    .click();
  dialog = page.getByRole("dialog");
  await dialog
    .getByLabel("Repository name", { exact: true })
    .fill("commit-analysis-service");
  await dialog
    .getByLabel("Provider repository ID")
    .fill("browser-" + Date.now());
  await dialog
    .getByLabel("Repository URL")
    .fill("https://example.invalid/commit-analysis-service");
  await dialog.getByLabel("Preferred language (optional)").fill("C++");
  await dialog
    .getByRole("button", { name: "Register repository", exact: true })
    .click();
  await expect(dialog).not.toBeVisible();
  await page
    .getByRole("link", { name: /commit-analysis-service main/ })
    .click();
  await page.getByRole("button", { name: "Request scan", exact: true }).click();
  dialog = page.getByRole("dialog");
  await dialog.getByLabel("Commit SHA", { exact: true }).fill("a".repeat(40));
  await dialog
    .getByRole("button", { name: "Request scan", exact: true })
    .click();
  await expect(dialog).not.toBeVisible();
  await page.getByRole("link", { name: "Scan jobs", exact: true }).click();
  await page.getByRole("link", { name: "a".repeat(12), exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "No analysis results" }),
  ).toBeVisible();
  await expect(
    page.getByText("Scan execution is not enabled", { exact: true }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Cancel request", exact: true })
    .click();
  await page
    .getByRole("dialog")
    .getByRole("button", { name: "Cancel request", exact: true })
    .click();
  await expect(page.getByText("cancelled", { exact: true })).toBeVisible();
  await page.getByRole("link", { name: "Model registry", exact: true }).click();
  await expect(page.getByText("16 registered")).toBeVisible();
  await page
    .getByRole("link", {
      name: "Inspect codejit-graphcodebert-code",
      exact: true,
    })
    .click();
  await expect(
    page.getByText("Deployment policy", { exact: true }),
  ).toBeVisible();
  await expect(page.getByText("Not selected", { exact: true })).toBeVisible();
  await page.getByRole("link", { name: "Overview", exact: true }).click();
  const screenshotDir = path.resolve("test-results/visual");
  mkdirSync(screenshotDir, { recursive: true });
  await expect(page.locator(".metric strong").nth(0)).toHaveText("1");
  await expect(page.locator(".metric strong").nth(1)).toHaveText("1");
  await page.screenshot({
    path: path.join(screenshotDir, "overview-desktop.png"),
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.locator(".sidebar")).not.toBeInViewport();
  await page.screenshot({
    path: path.join(screenshotDir, "overview-mobile.png"),
    fullPage: true,
  });
  await page.getByRole("button", { name: "Open navigation" }).click();
  await expect(
    page.getByRole("link", { name: "Organizations", exact: true }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Close navigation", exact: true })
    .first()
    .click();
  expect(await page.evaluate(() => Object.keys(localStorage))).toHaveLength(0);
  const cookie = (await context.cookies()).find(
    (c) => c.name === "vulnintel-session",
  );
  expect(cookie?.httpOnly).toBe(true);
  expect(cookie?.sameSite).toBe("Lax");
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.getByRole("button", { name: "Sign out", exact: true }).click();
  await page.waitForURL(
    (url) =>
      url.origin === "http://127.0.0.1:8180" || url.pathname === "/login",
  );
  expect(
    (
      await (
        await context.request.get("http://127.0.0.1:3100/api/session")
      ).json()
    ).authenticated,
  ).toBe(false);
  await page.goto("/overview");
  await expect(page).toHaveURL(/\/login/);
  await page.screenshot({
    path: path.join(screenshotDir, "login-desktop.png"),
    fullPage: true,
  });
});
