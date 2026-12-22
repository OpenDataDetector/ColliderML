import { defineConfig } from 'vitepress'

// The deploy workflow (Actions-based Pages, main only) sets
// VITEPRESS_BASE=/ColliderML/; leave the default for local `vitepress dev`.
// NB: the old /ColliderML/staging/ preview was dropped with the move off the
// gh-pages branch build (see deploy-docs.yml) — no workflow deploys `staging`.
const base = process.env.VITEPRESS_BASE ?? '/ColliderML/'

const config = defineConfig({
  title: 'ColliderML',
  description: 'A modern machine learning library for high-energy physics data analysis',
  lang: 'en-US',
  lastUpdated: true,
  base,

  
  // Fail the build on links to pages that do not exist (anchors are not checked)
  ignoreDeadLinks: false,

  themeConfig: {
    // logo: { src: '/logo.png', height: 32 },
    siteTitle: 'ColliderML',
    nav: [
      { text: 'Home', link: '/' },
      { text: 'Guide', link: '/guide/introduction' },
      { text: 'Library', link: '/library/overview' },
      { text: 'Visualize', link: '/visualize' },
      { text: 'Builder', link: '/builder' },
      { text: 'Spaces', link: '/spaces/overview' },
      { text: 'Appendices', link: '/appendices' }
    ],
    sidebar: {
      '/library/': [
        {
          text: 'Library',
          items: [
            { text: 'Overview', link: '/library/overview' },
            { text: 'CLI', link: '/library/cli' },
            { text: 'Loading', link: '/library/loading' },
            { text: 'Exploding', link: '/library/exploding' },
            { text: 'Linking', link: '/library/linking' },
            { text: 'Pile-up overlay', link: '/library/overlay' },
            { text: 'Physics utilities', link: '/library/physics' },
            { text: 'Simulate', link: '/library/simulate' },
            { text: 'Remote (SaaS)', link: '/library/remote' },
            { text: 'Tasks (benchmarks)', link: '/library/tasks' },
            { text: 'Benchmarks (timing)', link: '/library/benchmarks' },
          ],
        },
      ],
      '/guide/': [
        {
          text: 'Guide',
          items: [
            { text: 'Introduction', link: '/guide/introduction' },
            { text: 'Installation', link: '/guide/installation' },
            { text: 'Quickstart', link: '/guide/quickstart' },
            { text: 'Data structure', link: '/guide/data-structure' },
            { text: 'Platform tutorial', link: '/guide/tutorial' },
            { text: 'Local simulation', link: '/guide/simulation' },
            { text: 'Remote simulation', link: '/guide/remote-simulation' },
            { text: 'Large-scale production', link: '/guide/production' },
            { text: 'Benchmark tasks', link: '/guide/tasks' },
          ],
        },
      ],
      '/spaces/': [
        {
          text: 'HuggingFace Spaces',
          items: [
            { text: 'Overview', link: '/spaces/overview' },
            { text: 'Event Display', link: '/spaces/event-display' },
            { text: 'Simulation Form', link: '/spaces/simulation-form' },
            { text: 'Leaderboard', link: '/spaces/leaderboard' },
            { text: 'Model Zoo', link: '/spaces/model-zoo' },
          ],
        },
      ],
    },
    search: {
      provider: 'local',
      options: {
        _render(src: string, env: any) {
          // Exclude /internal/ pages from search index
          if (env.relativePath?.startsWith('internal/')) return ''
          return src
        }
      }
    },
    footer: {
      message: 'Released under the MIT License.',
      copyright: 'Copyright © 2024-present ColliderML Contributors'
    }
  },
  
  vite: {
    server: {
      proxy: {
        // ColliderML SaaS backend (sim API + copilot /v1/chat). Proxied so the
        // browser talks to one origin and the API key stays server-side.
        // Defaults to the deployed Render backend; override with COLLIDERML_BACKEND
        // (e.g. http://localhost:8000) to point at a local backend.
        '/v1': {
          target: process.env.COLLIDERML_BACKEND || 'https://colliderml-backend.onrender.com',
          changeOrigin: true,
        },
        '/nersc': {
          target: 'https://portal.nersc.gov/cfs/m4958/ColliderML',
          changeOrigin: true,
          rewrite: (path: string) => path.replace(/^\/nersc/, '')
        }
      }
    },
    resolve: {
      alias: {
        '@components': './components'
      }
    },
    plugins: []
  },
  
  vue: {
    template: {
      compilerOptions: {
        isCustomElement: (tag: string) => tag.includes('-')
      }
    }
  }
})

if (config.vite) {
  config.vite.optimizeDeps = {
    include: ['vue'],
    exclude: ['vitepress']
  }
}

export default config 