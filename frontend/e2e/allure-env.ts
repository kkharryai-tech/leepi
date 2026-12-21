/**
 * Writes Allure environment.properties for the Environment tab in reports.
 */

import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';

export function writeAllureEnvironment(resultsDir: string): void {
  const env = process.env.E2E_ENV || 'local';
  const lines = [
    `Environment=${env}`,
    `Frontend.URL=${env === 'local' ? 'http://localhost:3000' : 'https://leepi.ai'}`,
    `Backend.URL=${env === 'local' ? 'http://localhost:8001' : 'https://api.example.com'}`,
    `OS=${os.platform()} ${os.release()}`,
    `Node=${process.version}`,
    `Timestamp=${new Date().toISOString()}`,
  ];
  fs.mkdirSync(resultsDir, { recursive: true });
  fs.writeFileSync(path.join(resultsDir, 'environment.properties'), lines.join('\n'));
}
