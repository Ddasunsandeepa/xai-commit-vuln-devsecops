const uuid = "[0-9a-fA-F-]{36}";
const org = `/organizations/${uuid}`;
const read = [
  /^\/me$/,
  /^\/me\/memberships$/,
  /^\/organizations$/,
  new RegExp(`^${org}$`),
  new RegExp(`^${org}/(memberships|repositories|scan-jobs)$`),
  new RegExp(`^${org}/(repositories|scan-jobs)/${uuid}$`),
  /^\/models$/,
  /^\/models\/[a-z0-9.-]{1,100}\/versions\/[a-zA-Z0-9.-]{1,80}$/,
  /^\/(capabilities|health|ready)$/,
];
const write = [
  /^\/organizations$/,
  new RegExp(`^${org}/(memberships|repositories|scan-jobs)$`),
  new RegExp(`^${org}/repositories/${uuid}/archive$`),
  new RegExp(`^${org}/scan-jobs/${uuid}/cancel$`),
];
export function allowedPath(path: string, method: string) {
  return (method === "GET" ? read : method === "POST" ? write : []).some(
    (pattern) => pattern.test(path),
  );
}
