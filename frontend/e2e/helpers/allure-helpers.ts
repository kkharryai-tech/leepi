/**
 * Shared Allure annotation helpers for Leepi E2E journey specs.
 */

import * as allure from 'allure-js-commons';

/** Tag a test with its journey domain and number. */
export async function tagJourney(domain: string, journeyNumber: number): Promise<void> {
  await allure.epic(domain);
  await allure.feature(`Journey ${journeyNumber}`);
  await allure.label('journey', String(journeyNumber));
}

/** Set Allure severity based on test tags. */
export async function tagSeverity(tags: string[]): Promise<void> {
  if (tags.includes('@critical')) {
    await allure.severity('critical');
  } else if (tags.includes('@smoke')) {
    await allure.severity('blocker');
  } else if (tags.includes('@slow')) {
    await allure.severity('normal');
  } else {
    await allure.severity('minor');
  }
}

/** Wrap an action as a named Allure step with timing. */
export async function allureStep<T>(name: string, fn: () => Promise<T>): Promise<T> {
  return allure.step(name, async () => {
    return fn();
  });
}
