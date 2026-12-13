import { IBM_Plex_Mono, IBM_Plex_Sans, Source_Serif_4 } from 'next/font/google'
import './style.css'

const serif = Source_Serif_4({ subsets: ['latin'], variable: '--display', display: 'swap' })
const sans = IBM_Plex_Sans({ subsets: ['latin'], variable: '--body', display: 'swap' })
const mono = IBM_Plex_Mono({
  subsets: ['latin'],
  weight: ['400', '500'],
  variable: '--numbers',
  display: 'swap',
})
export const metadata = {
  title: 'Talent Market Scout',
  description: 'Ask a hiring question and inspect the postings behind your market brief.',
}
export const viewport = {
  themeColor: [
    { media: '(prefers-color-scheme: light)', color: '#f4f2ed' },
    { media: '(prefers-color-scheme: dark)', color: '#121715' },
  ],
}

export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={[serif.variable, sans.variable, mono.variable].join(' ')}>
      <body>{children}</body>
    </html>
  )
}
