import { sitemapFile } from '@/lib/sitemapStorage';
export const dynamic = 'force-dynamic';
export async function GET(_request:Request,{params}:{params:Promise<{path:string[]}>}) {
  return sitemapFile((await params).path);
}
