import { IBM_Plex_Mono, IBM_Plex_Sans, Source_Serif_4 } from 'next/font/google'
import type { Metadata } from 'next'
import './style.css'

const serif = Source_Serif_4({ subsets: ['latin'], variable: '--display', display: 'swap' })
const sans = IBM_Plex_Sans({ subsets: ['latin'], variable: '--body', display: 'swap' })
const mono = IBM_Plex_Mono({
  subsets: ['latin'],
  weight: ['400', '500'],
  variable: '--numbers',
  display: 'swap',
})
const description =
  'Who is hiring, what it pays and how hard the hire will be: a market brief where every figure opens the job postings behind it.'
// Link previews need absolute image URLs: SITE_URL is the public address, set at build time.
export const metadata: Metadata = {
  metadataBase: new URL(process.env.SITE_URL ?? 'http://localhost:8000'),
  title: 'Talent Market Scout',
  description,
  applicationName: 'Talent Market Scout',
  openGraph: {
    type: 'website',
    siteName: 'Talent Market Scout',
    title: 'Talent Market Scout',
    description,
  },
  twitter: { card: 'summary_large_image', title: 'Talent Market Scout', description },
}
export const viewport = {
  themeColor: [
    { media: '(prefers-color-scheme: light)', color: '#f4f2ed' },
    { media: '(prefers-color-scheme: dark)', color: '#121715' },
  ],
}

// Runs before first paint so a saved theme never flashes the system one; the browser bar
// colour follows once the theme-color tags are parsed. The server hashes it into the CSP.
const savedTheme = `try {
  var t = localStorage.getItem('scout-theme')
  if (t === 'light' || t === 'dark') {
    document.documentElement.dataset.theme = t
    document.addEventListener('DOMContentLoaded', function () {
      document.querySelectorAll('meta[name=theme-color]').forEach(function (m) {
        m.setAttribute('content', t === 'dark' ? '#121715' : '#f4f2ed')
      })
    })
  }
} catch (e) {}`

export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    // The theme script sets data-theme before React hydrates.
    <html
      lang="en"
      className={[serif.variable, sans.variable, mono.variable].join(' ')}
      suppressHydrationWarning
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: savedTheme }} />
      </head>
      <body>{children}</body>
    </html>
  )
}
