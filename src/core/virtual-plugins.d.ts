declare module "virtual:anmetal-plugins" {
  import type { ParametersSchema, PluginImpl, PluginMeta } from "./types";

  export interface DiscoveredPluginPackage {
    meta: PluginMeta;
    parameters: ParametersSchema;
    impl: PluginImpl;
  }

  export const discoveredPluginPackages: DiscoveredPluginPackage[];
}
