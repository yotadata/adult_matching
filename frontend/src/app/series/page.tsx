import { Metadata } from 'next';
import { notFound, permanentRedirect } from 'next/navigation';
import { CatalogIndex, catalogIndexMetadata } from '@/components/CatalogPage';
import { parsePage } from '@/lib/videoListing';

export const dynamic = 'force-dynamic';

type Props = { searchParams: Promise<{ page?: string | string[] }> };

export async function generateMetadata({ searchParams }: Props): Promise<Metadata> {
  return catalogIndexMetadata('series', parsePage((await searchParams).page) ?? 1);
}

export default async function Page({ searchParams }: Props) {
  const raw = (await searchParams).page;
  const page = parsePage(raw);
  if (page === null) notFound();
  if (raw !== undefined && page === 1) permanentRedirect('/series');
  return <CatalogIndex kind="series" page={page} />;
}
